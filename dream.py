from __future__ import annotations

import base64
import io
import json
import queue
import threading
import uuid
from typing import List

import numpy as np
from flask import Blueprint, Response, jsonify, request, stream_with_context
from PIL import Image

from deepdream import DEFAULT_LAYERS, DreamCancelledError, generate_deepdream


dream_bp = Blueprint("dream", __name__, url_prefix="/api/dream")
active_jobs: dict[str, threading.Event] = {}
active_jobs_lock = threading.Lock()


def _parse_string_list(raw: str | None, default: List[str]) -> List[str]:
    if not raw:
        return default
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    return parts or default


def _parse_float_list(raw: str | None, expected_len: int) -> List[float]:
    if not raw:
        return [1.0] * expected_len

    values = [item.strip() for item in raw.split(",") if item.strip()]
    parsed = [float(item) for item in values]

    if len(parsed) != expected_len:
        raise ValueError("Number of layer coefficients must match number of layers")

    return parsed


def _get_int(name: str, default: int) -> int:
    raw = request.form.get(name)
    return default if raw is None or raw == "" else int(raw)


def _get_float(name: str, default: float) -> float:
    raw = request.form.get(name)
    return default if raw is None or raw == "" else float(raw)


@dream_bp.post("/stream")
def deepdream_stream_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    uploaded_file = request.files["image"]
    if uploaded_file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    try:
        input_image = Image.open(uploaded_file.stream).convert("RGB")
        image_array = np.array(input_image)

        layers = _parse_string_list(request.form.get("layers"), default=DEFAULT_LAYERS)
        layer_coeffs = _parse_float_list(request.form.get("layer_coeffs"), expected_len=len(layers))
        steps_per_octave = _get_int("steps_per_octave", 100)
        step_size = _get_float("step_size", 0.01)
        octaves = _get_int("octaves", 3)
        octave_scale = _get_float("octave_scale", 1.3)
        max_dim = _get_int("max_dim", 512)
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
            result = generate_deepdream(
                image=image_array,
                layer_names=layers,
                layer_weights=layer_coeffs,
                steps_per_octave=steps_per_octave,
                step_size=step_size,
                octaves=octaves,
                octave_scale=octave_scale,
                max_dim=max_dim,
                progress_callback=on_progress,
                should_cancel=cancel_event.is_set,
            )

            output = io.BytesIO()
            Image.fromarray(result).save(output, format="PNG")
            encoded_image = base64.b64encode(output.getvalue()).decode("ascii")
            event_queue.put({"type": "result", "image_base64": encoded_image})
        except DreamCancelledError:
            event_queue.put({"type": "cancelled", "message": "Job cancelled"})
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


@dream_bp.post("/cancel")
def deepdream_cancel_endpoint():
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
