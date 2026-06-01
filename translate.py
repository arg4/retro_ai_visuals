from __future__ import annotations

import base64
import io
import json
import queue
import threading
import uuid
from collections.abc import Callable

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request, stream_with_context
from PIL import Image


translate_bp = Blueprint("translate", __name__, url_prefix="/api/translate")
active_jobs: dict[str, threading.Event] = {}
active_jobs_lock = threading.Lock()


class TranslateCancelledError(Exception):
    pass


def _match_lab_channels(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target, cv2.COLOR_RGB2LAB).astype(np.float32)

    src_mean = source_lab.reshape(-1, 3).mean(axis=0)
    src_std = source_lab.reshape(-1, 3).std(axis=0) + 1e-6
    tgt_mean = target_lab.reshape(-1, 3).mean(axis=0)
    tgt_std = target_lab.reshape(-1, 3).std(axis=0) + 1e-6

    transferred = (source_lab - src_mean) * (tgt_std / src_std) + tgt_mean
    transferred = np.clip(transferred, 0, 255).astype(np.uint8)
    return cv2.cvtColor(transferred, cv2.COLOR_LAB2RGB)


def generate_translation(
    image: np.ndarray,
    reference: np.ndarray,
    blend: float = 0.85,
    smooth: int = 3,
    progress_callback: Callable[[dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "starting",
                "progress": 0.0,
                "completed_steps": 0,
                "total_steps": 3,
                "message": "Preparing translation",
            }
        )

    if should_cancel and should_cancel():
        raise TranslateCancelledError("Translation job was cancelled")

    translated = _match_lab_channels(image, reference)

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "matching",
                "progress": 0.66,
                "completed_steps": 2,
                "total_steps": 3,
                "message": "Applying color-domain transfer",
            }
        )

    mixed = cv2.addWeighted(image, 1.0 - blend, translated, blend, 0)
    if smooth > 0:
        kernel = max(1, smooth * 2 + 1)
        mixed = cv2.GaussianBlur(mixed, (kernel, kernel), 0)

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "complete",
                "progress": 1.0,
                "completed_steps": 3,
                "total_steps": 3,
                "message": "Translation complete",
            }
        )

    return mixed


@translate_bp.post("/stream")
def translate_stream_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "No input image uploaded"}), 400
    if "reference" not in request.files:
        return jsonify({"error": "No reference image uploaded"}), 400

    image_upload = request.files["image"]
    ref_upload = request.files["reference"]

    if image_upload.filename == "":
        return jsonify({"error": "No input image selected"}), 400
    if ref_upload.filename == "":
        return jsonify({"error": "No reference image selected"}), 400

    try:
        image = np.array(Image.open(image_upload.stream).convert("RGB"))
        reference = np.array(Image.open(ref_upload.stream).convert("RGB"))
        blend = float(request.form.get("blend", "0.85"))
        smooth = int(request.form.get("smooth", "3"))
        blend = float(np.clip(blend, 0.0, 1.0))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    event_queue: queue.Queue[dict] = queue.Queue()
    job_id = str(uuid.uuid4())
    cancel_event = threading.Event()

    with active_jobs_lock:
        active_jobs[job_id] = cancel_event

    def on_progress(event: dict):
        event_queue.put(event)

    def worker():
        try:
            result = generate_translation(
                image=image,
                reference=reference,
                blend=blend,
                smooth=smooth,
                progress_callback=on_progress,
                should_cancel=cancel_event.is_set,
            )
            output = io.BytesIO()
            Image.fromarray(result).save(output, format="PNG")
            encoded_image = base64.b64encode(output.getvalue()).decode("ascii")
            event_queue.put({"type": "result", "image_base64": encoded_image})
        except TranslateCancelledError:
            event_queue.put({"type": "cancelled", "message": "Translation job cancelled"})
        except Exception as exc:
            event_queue.put({"type": "error", "error": str(exc)})
        finally:
            with active_jobs_lock:
                active_jobs.pop(job_id, None)
            event_queue.put({"type": "done"})

    threading.Thread(target=worker, daemon=True).start()

    @stream_with_context
    def generate_events():
        yield json.dumps({"type": "job", "job_id": job_id}) + "\n"
        while True:
            event = event_queue.get()
            yield json.dumps(event) + "\n"
            if event.get("type") == "done":
                break

    return Response(generate_events(), mimetype="application/x-ndjson")


@translate_bp.post("/cancel")
def translate_cancel_endpoint():
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id") or request.form.get("job_id")
    if not job_id:
        return jsonify({"error": "job_id is required"}), 400

    with active_jobs_lock:
        cancel_event = active_jobs.get(job_id)

    if cancel_event is None:
        return jsonify({"status": "not_found"}), 404

    cancel_event.set()
    return jsonify({"status": "cancelling", "job_id": job_id})
