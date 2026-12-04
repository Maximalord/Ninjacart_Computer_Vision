"""CNN and transfer-learning architectures extracted from the academic notebook."""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from .augmentation import cnn_augmentation, transfer_augmentation

TRANSFER_SPECS = {
    "VGG16": (4, "caffe", False),
    "ResNet50": (30, "caffe", False),
    "MobileNetV2": (30, "tf", False),
    "VGG19": (5, "caffe", True),
    "MobileNet": (30, "tf", True),
}


def baseline_cnn(shape: tuple[int, int, int], classes: int) -> keras.Model:
    blocks = [layers.Input(shape=shape)]
    for filters in (32, 64, 128):
        blocks.extend([
            layers.Conv2D(filters, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),
        ])
    return keras.Sequential([
        *blocks, layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dense(classes, activation="softmax", dtype="float32"),
    ], name="Baseline_CNN")


def improved_cnn(shape: tuple[int, int, int], classes: int, seed: int) -> keras.Model:
    penalty = keras.regularizers.l2(1e-4)
    inputs = keras.Input(shape=shape, name="image_input")
    x = cnn_augmentation(seed)(inputs)
    for filters, dropout in ((32, 0.10), (64, 0.20), (128, 0.30), (256, 0.35)):
        for _ in range(2):
            x = layers.Conv2D(
                filters, 3, padding="same", use_bias=False,
                kernel_initializer="he_normal", kernel_regularizer=penalty,
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, use_bias=False, kernel_regularizer=penalty)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)
    outputs = layers.Dense(classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="Improved_CNN")


def backbone_input(x, mode: str):
    """Embed ImageNet preprocessing with serializable Keras layers."""
    if mode == "tf":
        return layers.Rescaling(2.0, offset=-1.0, name="mobilenet_preprocessing")(x)
    x = layers.Rescaling(255.0, name="restore_pixel_range")(x)
    return layers.Conv2D(
        3, 1, trainable=False,
        kernel_initializer=keras.initializers.Constant(
            np.fliplr(np.eye(3, dtype=np.float32)).reshape(1, 1, 3, 3)
        ),
        bias_initializer=keras.initializers.Constant([-103.939, -116.779, -123.68]),
        name="imagenet_preprocessing",
    )(x)


def transfer_model(
    name: str, shape: tuple[int, int, int], classes: int, seed: int, *, imagenet: bool
) -> tuple[keras.Model, str]:
    """Build the notebook's frozen-head experiment and return the nested backbone name."""
    _, preprocessing, supplementary = TRANSFER_SPECS[name]
    constructor = getattr(keras.applications, name)
    backbone = constructor(
        weights="imagenet" if imagenet else None, include_top=False, input_shape=shape
    )
    backbone.trainable = False
    inputs = keras.Input(shape=shape, name=None if supplementary else "image_input")
    x = transfer_augmentation(seed, supplementary=supplementary)(inputs)
    x = backbone_input(x, preprocessing)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name=None if supplementary else "global_average_pooling")(x)
    x = layers.Dense(
        128, use_bias=False, kernel_initializer="glorot_uniform" if supplementary else "he_normal",
        kernel_regularizer=keras.regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(
        classes, activation="softmax", dtype="float32",
        name=None if supplementary else "predictions",
    )(x)
    return keras.Model(inputs, outputs, name=f"{name}_Transfer"), backbone.name


def enable_fine_tuning(model: keras.Model, backbone_name: str, depth: int) -> None:
    backbone = model.get_layer(backbone_name)
    backbone.trainable = True
    cutoff = len(backbone.layers) - depth
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff and not isinstance(layer, layers.BatchNormalization)
