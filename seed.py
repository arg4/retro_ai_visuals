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


seed_bp = Blueprint("seed", __name__, url_prefix="/api/seed")
active_jobs: dict[str, threading.Event] = {}
active_jobs_lock = threading.Lock()


class SeedCancelledError(Exception):
    pass


def _norm_channel(channel: np.ndarray) -> np.ndarray:
    c_min = float(channel.min())
    c_max = float(channel.max())
    if c_max - c_min < 1e-8:
        return np.zeros_like(channel)
    return (channel - c_min) / (c_max - c_min)


def generate_seed_art(
    width: int = 512,
    height: int = 512,
    seed: int = 42,
    layers: int = 5,
    saturation: float = 1.2,
    progress_callback: Callable[[dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    channels: list[np.ndarray] = []

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "starting",
                "progress": 0.0,
                "completed_steps": 0,
                "total_steps": 3,
                "message": "Initializing latent noise",
            }
        )

    for c in range(3):
        if should_cancel and should_cancel():
            raise SeedCancelledError("Seed job was cancelled")

        accum = np.zeros((height, width), dtype=np.float32)
        for i in range(layers):
            octave_h = max(8, height // (2 ** (i + 1)))
            octave_w = max(8, width // (2 ** (i + 1)))
            noise = rng.standard_normal((octave_h, octave_w)).astype(np.float32)
            noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
            weight = 1.0 / (i + 1)
            accum += weight * noise

        channel = _norm_channel(accum)
        channels.append(channel)

        if progress_callback:
            progress_callback(
                {
                    "type": "progress",
                    "stage": "synthesizing",
                    "progress": (c + 1) / 3,
                    "completed_steps": c + 1,
                    "total_steps": 3,
                    "message": f"Synthesizing channel {c + 1}/3",
                }
            )

    image = np.stack(channels, axis=-1)
    hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "complete",
                "progress": 1.0,
                "completed_steps": 3,
                "total_steps": 3,
                "message": "Seed image complete",
            }
        )

    return image


@seed_bp.post("/stream")
def seed_stream_endpoint():
    try:
        width = int(request.form.get("width", "512"))
        height = int(request.form.get("height", "512"))
        seed = int(request.form.get("seed", "42"))
        layers = int(request.form.get("layers", "5"))
        saturation = float(request.form.get("saturation", "1.2"))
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
            result = generate_seed_art(
                width=width,
                height=height,
                seed=seed,
                layers=layers,
                saturation=saturation,
                progress_callback=on_progress,
                should_cancel=cancel_event.is_set,
            )
            output = io.BytesIO()
            Image.fromarray(result).save(output, format="PNG")
            encoded_image = base64.b64encode(output.getvalue()).decode("ascii")
            event_queue.put({"type": "result", "image_base64": encoded_image})
        except SeedCancelledError:
            event_queue.put({"type": "cancelled", "message": "Seed job cancelled"})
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


@seed_bp.post("/cancel")
def seed_cancel_endpoint():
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
