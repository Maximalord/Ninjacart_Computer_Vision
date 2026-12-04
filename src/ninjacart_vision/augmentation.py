"""Training-only augmentation matching the three notebook variants."""

from tensorflow import keras
from tensorflow.keras import layers


def cnn_augmentation(seed: int) -> keras.Sequential:
    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.10, fill_mode="reflect", seed=seed + 1),
        layers.RandomZoom(0.15, 0.15, fill_mode="reflect", seed=seed + 2),
        layers.RandomTranslation(0.10, 0.10, fill_mode="reflect", seed=seed + 3),
        layers.RandomContrast(0.15, seed=seed + 4),
    ], name="Data_Augmentation")


def transfer_augmentation(seed: int, *, supplementary: bool) -> keras.Sequential:
    if supplementary:
        return keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08, fill_mode="reflect"),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomContrast(0.10, value_range=(0.0, 1.0)),
        ], name="Transfer_Augmentation")

    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.08, fill_mode="reflect", seed=seed + 1),
        layers.RandomZoom(0.10, 0.10, fill_mode="reflect", seed=seed + 2),
        layers.RandomTranslation(0.08, 0.08, fill_mode="reflect", seed=seed + 3),
        layers.RandomContrast(0.10, value_range=(0.0, 1.0), seed=seed + 4),
    ], name="Transfer_Data_Augmentation")
