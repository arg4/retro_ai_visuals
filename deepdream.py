from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import tensorflow as tf

DEFAULT_LAYERS = ["mixed3", "mixed5"]


class DreamCancelledError(Exception):
    pass


def _build_dream_model(layer_names: Sequence[str]) -> tf.keras.Model:
    base_model = tf.keras.applications.InceptionV3(include_top=False, weights="imagenet")
    base_model.trainable = False
    outputs = [base_model.get_layer(name).output for name in layer_names]
    return tf.keras.Model(inputs=base_model.input, outputs=outputs)


def preprocess_image(image: np.ndarray, max_dim: int = 512) -> tf.Tensor:
    img = tf.convert_to_tensor(image, dtype=tf.float32)
    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = tf.reduce_max(shape)
    scale = max_dim / long_dim
    new_shape = tf.cast(shape * scale, tf.int32)
    img = tf.image.resize(img, new_shape)
    img = tf.keras.applications.inception_v3.preprocess_input(img)
    return img[tf.newaxis, ...]


def deprocess_image(img: tf.Tensor) -> np.ndarray:
    img = tf.squeeze(img, axis=0)
    img = (img + 1.0) * 127.5
    img = tf.clip_by_value(img, 0, 255)
    return tf.cast(img, tf.uint8).numpy()


class DeepDream(tf.Module):
    def __init__(self, model: tf.keras.Model, layer_weights: Sequence[float]):
        super().__init__()
        self.model = model
        self.layer_weights = tuple(float(weight) for weight in layer_weights)

    @tf.function(
        input_signature=(
            tf.TensorSpec(shape=[None, None, None, 3], dtype=tf.float32),
            tf.TensorSpec(shape=[], dtype=tf.int32),
            tf.TensorSpec(shape=[], dtype=tf.float32),
        )
    )
    def __call__(self, img: tf.Tensor, steps: tf.Tensor, step_size: tf.Tensor):
        loss = tf.constant(0.0)
        for _ in tf.range(steps):
            with tf.GradientTape() as tape:
                tape.watch(img)
                activations = self.model(img)
                if isinstance(activations, tf.Tensor):
                    activations = [activations]

                losses = []
                for index, activation in enumerate(activations):
                    weight = tf.cast(self.layer_weights[index], activation.dtype)
                    losses.append(weight * tf.reduce_mean(activation))

                loss = tf.add_n(losses)

            gradients = tape.gradient(loss, img)
            gradients /= tf.math.reduce_std(gradients) + 1e-8
            img = img + gradients * step_size
            img = tf.clip_by_value(img, -1, 1)

        return loss, img


def generate_deepdream(
    image: np.ndarray,
    layer_names: Iterable[str] | None = None,
    layer_weights: Iterable[float] | None = None,
    steps_per_octave: int = 100,
    step_size: float = 0.01,
    octaves: int = 3,
    octave_scale: float = 1.3,
    max_dim: int = 512,
    progress_callback: Callable[[dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    selected_layers = list(layer_names or DEFAULT_LAYERS)
    weights = list(layer_weights or [1.0] * len(selected_layers))

    if len(selected_layers) != len(weights):
        raise ValueError("layer_names and layer_weights must have the same length")

    img = preprocess_image(image=image, max_dim=max_dim)
    base_shape = tf.cast(tf.shape(img)[1:3], tf.float32)

    dream_model = _build_dream_model(selected_layers)
    deepdream = DeepDream(model=dream_model, layer_weights=weights)
    total_steps = steps_per_octave * octaves
    completed_steps = 0

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "starting",
                "octave": 0,
                "octaves": octaves,
                "steps_in_octave": 0,
                "steps_per_octave": steps_per_octave,
                "completed_steps": 0,
                "total_steps": total_steps,
                "progress": 0.0,
                "message": "Initializing DeepDream model",
            }
        )

    if should_cancel and should_cancel():
        raise DreamCancelledError("DeepDream job was cancelled")

    for octave in range(octaves):
        if should_cancel and should_cancel():
            raise DreamCancelledError("DeepDream job was cancelled")

        if octave > 0:
            new_size = tf.cast(base_shape * (octave_scale ** octave), tf.int32)
            img = tf.image.resize(img, new_size)

        steps_remaining = steps_per_octave
        steps_done_in_octave = 0
        while steps_remaining > 0:
            if should_cancel and should_cancel():
                raise DreamCancelledError("DeepDream job was cancelled")

            run_steps = tf.constant(min(100, steps_remaining), dtype=tf.int32)
            loss, img = deepdream(img, run_steps, tf.constant(step_size, dtype=tf.float32))
            chunk_steps = int(run_steps.numpy())
            steps_remaining -= chunk_steps
            steps_done_in_octave += chunk_steps
            completed_steps += chunk_steps

            if progress_callback:
                progress_callback(
                    {
                        "type": "progress",
                        "stage": "dreaming",
                        "octave": octave + 1,
                        "octaves": octaves,
                        "steps_in_octave": steps_done_in_octave,
                        "steps_per_octave": steps_per_octave,
                        "completed_steps": completed_steps,
                        "total_steps": total_steps,
                        "progress": completed_steps / max(total_steps, 1),
                        "loss": float(loss.numpy()),
                        "message": f"Octave {octave + 1}/{octaves}",
                    }
                )

    if progress_callback:
        progress_callback(
            {
                "type": "progress",
                "stage": "complete",
                "octave": octaves,
                "octaves": octaves,
                "steps_in_octave": steps_per_octave,
                "steps_per_octave": steps_per_octave,
                "completed_steps": total_steps,
                "total_steps": total_steps,
                "progress": 1.0,
                "message": "DeepDream complete",
            }
        )

    return deprocess_image(img)
