"""Shared RGB image decoding and TensorFlow input pipelines."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def read_image(path: Path) -> Image.Image:
    """Decode an image, apply EXIF orientation, and return an independent RGB image."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def preprocess_image(path: Path, size: int) -> np.ndarray:
    """Preserve aspect ratio with black padding and normalize pixels to [0, 1]."""
    image = ImageOps.pad(
        read_image(path), (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0)
    )
    return np.asarray(image, dtype=np.float32) / 255.0


def image_batches(root: Path, records: list[dict], size: int, batch_size: int, seed: int,
                  *, shuffle: bool = False):
    """Build a batched dataset with deterministic evaluation ordering."""
    import tensorflow as tf

    paths = [str(root / record["path"]) for record in records]
    labels = [record["label"] for record in records]

    def decode(path, label):
        image = tf.numpy_function(
            lambda value: preprocess_image(Path(value.decode("utf-8")), size),
            [path],
            tf.float32,
        )
        return tf.ensure_shape(image, (size, size, 3)), label

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(len(records), seed=seed, reshuffle_each_iteration=True)
    return dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)
