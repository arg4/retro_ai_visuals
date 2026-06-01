from __future__ import annotations

import base64
import io
import json
import queue
import threading
import uuid
from collections.abc import Callable

import numpy as np
import tensorflow as tf
from flask import Blueprint, Response, jsonify, request, stream_with_context
from PIL import Image


style_bp = Blueprint("style", __name__, url_prefix="/api/style")
active_jobs: dict[str, threading.Event] = {}
active_jobs_lock = threading.Lock()

STYLE_LAYERS = [
    "block1_conv1",
    "block2_conv1",
    "block3_conv1",
    "block4_conv1",
    "block5_conv1",
]
CONTENT_LAYERS = ["block5_conv2"]


class StyleCancelledError(Exception):
    pass


def _vgg_layers(layer_names: list[str]) -> tf.keras.Model:
    vgg = tf.keras.applications.VGG19(include_top=False, weights="imagenet")
    vgg.trainable = False
    outputs = [vgg.get_layer(name).output for name in layer_names]
    return tf.keras.Model([vgg.input], outputs)


def _gram_matrix(input_tensor: tf.Tensor) -> tf.Tensor:
    result = tf.linalg.einsum("bijc,bijd->bcd", input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / num_locations


class StyleContentModel(tf.keras.models.Model):
    def __init__(self, style_layers: list[str], content_layers: list[str]):
        super().__init__()
        self.vgg = _vgg_layers(style_layers + content_layers)
        self.style_layers = style_layers
        self.content_layers = content_layers
        self.num_style_layers = len(style_layers)
        self.vgg.trainable = False

    def call(self, inputs: tf.Tensor):
        preprocessed_input = tf.keras.applications.vgg19.preprocess_input(inputs * 255.0)
        outputs = self.vgg(preprocessed_input)
        style_outputs, content_outputs = (
            outputs[: self.num_style_layers],
            outputs[self.num_style_layers :],
        )
        style_outputs = [_gram_matrix(style_output) for style_output in style_outputs]

        content_dict = {
            content_name: value for content_name, value in zip(self.content_layers, content_outputs)
        }

        style_dict = {style_name: value for style_name, value in zip(self.style_layers, style_outputs)}
        return {"content": content_dict, "style": style_dict}


def _load_image(image: np.ndarray, max_dim: int) -> tf.Tensor:
    tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    tensor = tensor / 255.0
    shape = tf.cast(tf.shape(tensor)[:-1], tf.float32)
    scale = tf.cast(max_dim, tf.float32) / tf.reduce_max(shape)
    new_shape = tf.cast(shape * scale, tf.int32)
    tensor = tf.image.resize(tensor, new_shape)
    return tensor[tf.newaxis, :]


def _tensor_to_image(image: tf.Tensor) -> np.ndarray:
    image = tf.squeeze(image, axis=0)
    image = tf.clip_by_value(image * 255.0, 0.0, 255.0)
    return tf.cast(image, tf.uint8).numpy()


def generate_style_transfer(
    content_image: np.ndarray,
    style_image: np.ndarray,
    max_dim: int = 768,
    steps: int = 250,
    style_weight: float = 1e-2,
    content_weight: float = 1e4,
    tv_weight: float = 30.0,
    progress_callback: Callable[[dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    extractor = StyleContentModel(STYLE_LAYERS, CONTENT_LAYERS)

    content_tensor = _load_image(content_image, max_dim=max_dim)
    style_tensor = _load_image(style_image, max_dim=max_dim)

    style_targets = extractor(style_tensor)["style"]
    content_targets = extractor(content_tensor)["content"]

    image = tf.Variable(content_tensor)
    opt = tf.keras.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "starting",
                "progress": 0.0,
                "completed_steps": 0,
                "total_steps": steps,
                "message": "Initializing VGG19 style transfer",
            }
        )

    for step in range(1, steps + 1):
        if should_cancel and should_cancel():
            raise StyleCancelledError("Style job was cancelled")

        with tf.GradientTape() as tape:
            outputs = extractor(image)
            style_outputs = outputs["style"]
            content_outputs = outputs["content"]

            style_loss = tf.add_n(
                [tf.reduce_mean((style_outputs[name] - style_targets[name]) ** 2) for name in STYLE_LAYERS]
            )
            style_loss *= style_weight / len(STYLE_LAYERS)

            content_loss = tf.add_n(
                [
                    tf.reduce_mean((content_outputs[name] - content_targets[name]) ** 2)
                    for name in CONTENT_LAYERS
                ]
            )
            content_loss *= content_weight / len(CONTENT_LAYERS)

            tv_loss = tv_weight * tf.image.total_variation(image)
            total_loss = style_loss + content_loss + tv_loss

        grad = tape.gradient(total_loss, image)
        opt.apply_gradients([(grad, image)])
        image.assign(tf.clip_by_value(image, 0.0, 1.0))

        if progress_callback and (step == 1 or step % 5 == 0 or step == steps):
            progress_callback(
                {
                    "type": "progress",
                    "stage": "stylizing",
                    "progress": step / max(steps, 1),
                    "completed_steps": step,
                    "total_steps": steps,
                    "loss": float(total_loss.numpy()),
                    "message": f"Style step {step}/{steps}",
                }
            )

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "complete",
                "progress": 1.0,
                "completed_steps": steps,
                "total_steps": steps,
                "message": "Style transfer complete",
            }
        )

    return _tensor_to_image(image)


@style_bp.post("/stream")
def style_stream_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "No content image uploaded"}), 400
    if "style_image" not in request.files:
        return jsonify({"error": "No style image uploaded"}), 400

    content_upload = request.files["image"]
    style_upload = request.files["style_image"]

    if content_upload.filename == "":
        return jsonify({"error": "No content image selected"}), 400
    if style_upload.filename == "":
        return jsonify({"error": "No style image selected"}), 400

    try:
        content_image = np.array(Image.open(content_upload.stream).convert("RGB"))
        style_image = np.array(Image.open(style_upload.stream).convert("RGB"))

        steps = int(request.form.get("steps", "220"))
        max_dim = int(request.form.get("max_dim", "768"))
        style_weight = float(request.form.get("style_weight", "0.01"))
        content_weight = float(request.form.get("content_weight", "10000"))
        tv_weight = float(request.form.get("tv_weight", "30.0"))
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
            result = generate_style_transfer(
                content_image=content_image,
                style_image=style_image,
                max_dim=max_dim,
                steps=steps,
                style_weight=style_weight,
                content_weight=content_weight,
                tv_weight=tv_weight,
                progress_callback=on_progress,
                should_cancel=cancel_event.is_set,
            )
            output = io.BytesIO()
            Image.fromarray(result).save(output, format="PNG")
            encoded_image = base64.b64encode(output.getvalue()).decode("ascii")
            event_queue.put({"type": "result", "image_base64": encoded_image})
        except StyleCancelledError:
            event_queue.put({"type": "cancelled", "message": "Style job cancelled"})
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


@style_bp.post("/cancel")
def style_cancel_endpoint():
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
