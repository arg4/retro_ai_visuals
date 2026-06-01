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


fill_bp = Blueprint("fill", __name__, url_prefix="/api/fill")
active_jobs: dict[str, threading.Event] = {}
active_jobs_lock = threading.Lock()


class FillCancelledError(Exception):
    pass


def _prepare_mask(mask_image: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    if mask_image.ndim == 3:
        gray = cv2.cvtColor(mask_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = mask_image

    if gray.shape != output_shape:
        gray = cv2.resize(gray, (output_shape[1], output_shape[0]), interpolation=cv2.INTER_NEAREST)

    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return binary


def generate_fill_overpaint(
    image: np.ndarray,
    mask: np.ndarray,
    radius: int = 3,
    method: str = "telea",
    passes: int = 2,
    progress_callback: Callable[[dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    output = image.copy()
    mask_bin = _prepare_mask(mask, output.shape[:2])

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "starting",
                "progress": 0.0,
                "completed_steps": 0,
                "total_steps": passes,
                "message": "Preparing overpaint mask",
            }
        )

    inpaint_flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS

    for i in range(1, passes + 1):
        if should_cancel and should_cancel():
            raise FillCancelledError("Fill job was cancelled")

        output = cv2.inpaint(output, mask_bin, radius, inpaint_flag)

        if progress_callback:
            progress_callback(
                {
                    "type": "progress",
                    "stage": "overpainting",
                    "progress": i / max(passes, 1),
                    "completed_steps": i,
                    "total_steps": passes,
                    "message": f"Overpaint pass {i}/{passes}",
                }
            )

    # Slight stylization keeps the output in a more painterly retro inpaint style.
    stylized = cv2.bilateralFilter(output, d=7, sigmaColor=45, sigmaSpace=45)

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "complete",
                "progress": 1.0,
                "completed_steps": passes,
                "total_steps": passes,
                "message": "Overpaint complete",
            }
        )

    return stylized


@fill_bp.post("/stream")
def fill_stream_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "No input image uploaded"}), 400
    if "mask" not in request.files:
        return jsonify({"error": "No mask image uploaded"}), 400

    image_upload = request.files["image"]
    mask_upload = request.files["mask"]

    if image_upload.filename == "":
        return jsonify({"error": "No input image selected"}), 400
    if mask_upload.filename == "":
        return jsonify({"error": "No mask image selected"}), 400

    try:
        image = np.array(Image.open(image_upload.stream).convert("RGB"))
        mask = np.array(Image.open(mask_upload.stream).convert("L"))
        radius = int(request.form.get("radius", "3"))
        passes = int(request.form.get("passes", "2"))
        method = request.form.get("method", "telea").lower()
        if method not in {"telea", "ns"}:
            raise ValueError("method must be 'telea' or 'ns'")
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
            result = generate_fill_overpaint(
                image=image,
                mask=mask,
                radius=radius,
                method=method,
                passes=passes,
                progress_callback=on_progress,
                should_cancel=cancel_event.is_set,
            )
            output = io.BytesIO()
            Image.fromarray(result).save(output, format="PNG")
            encoded_image = base64.b64encode(output.getvalue()).decode("ascii")
            event_queue.put({"type": "result", "image_base64": encoded_image})
        except FillCancelledError:
            event_queue.put({"type": "cancelled", "message": "Fill job cancelled"})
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


@fill_bp.post("/cancel")
def fill_cancel_endpoint():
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
