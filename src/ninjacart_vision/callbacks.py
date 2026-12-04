"""Validation-loss checkpoints, progress logs, and learning-rate scheduling."""

from pathlib import Path

from tensorflow import keras


def training_callbacks(run: Path, phase: str, patience: int, *, transfer: bool) -> list:
    checkpoint = run / "checkpoints" / f"{phase}.keras"
    checkpoint.parent.mkdir(exist_ok=True)
    log_dir = run / "tensorboard" / phase
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2 if transfer else 3,
            min_lr=1e-7 if transfer else 1e-6,
        ),
        keras.callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=0 if transfer else 1),
        keras.callbacks.CSVLogger(str(run / f"{phase}_history.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]
