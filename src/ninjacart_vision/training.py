"""Train a single architecture using the prepared train and validation splits."""

from dataclasses import asdict
import logging
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
from tensorflow import keras

from .callbacks import training_callbacks
from .config import Config
from .dataset import write_json
from .models import (
    TRANSFER_SPECS, baseline_cnn, enable_fine_tuning, improved_cnn, transfer_model,
)
from .preprocessing import image_batches

LOGGER = logging.getLogger(__name__)


def fit_phase(model: keras.Model, train, validation, run: Path, phase: str,
              epochs: int, rate: float, patience: int, *, transfer: bool) -> tuple[float, Path]:
    LOGGER.info("Training phase %s for up to %s epochs", phase, epochs)
    model.compile(
        optimizer=keras.optimizers.Adam(rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    history = model.fit(
        train, validation_data=validation, epochs=epochs,
        callbacks=training_callbacks(run, phase, patience, transfer=transfer),
    ).history
    losses = np.asarray(history.get("val_loss", []))
    finite_losses = losses[np.isfinite(losses)]
    checkpoint = run / "checkpoints" / f"{phase}.keras"
    if not finite_losses.size or not checkpoint.is_file():
        raise RuntimeError(f"Phase {phase} did not produce a valid validation checkpoint.")
    return float(finite_losses.min()), checkpoint


def train_model(config: Config, name: str, root: Path, manifest: dict) -> Path:
    """Choose the checkpoint by validation loss and export its saved preprocessing contract."""
    keras.utils.set_random_seed(config.seed)
    size, classes = config.image_size, len(manifest["class_names"])
    shape = (size, size, 3)
    run = config.runs / f"{name}-{uuid4().hex[:12]}"
    run.mkdir(parents=True)
    write_json(run / "manifest.json", manifest)

    train = image_batches(root, manifest["splits"]["train"], size, config.batch_size,
                          config.seed, shuffle=True)
    validation = image_batches(root, manifest["splits"]["validation"], size, config.batch_size,
                               config.seed)

    if name in TRANSFER_SPECS:
        model, backbone_name = transfer_model(name, shape, classes, config.seed,
                                              imagenet=config.imagenet)
        head = fit_phase(model, train, validation, run, "head", config.head_epochs,
                         config.head_learning_rate, 4, transfer=True)
        model = keras.models.load_model(head[1], compile=False)
        enable_fine_tuning(model, backbone_name, TRANSFER_SPECS[name][0])
        fine = fit_phase(model, train, validation, run, "fine_tune", config.fine_tune_epochs,
                         config.fine_tune_learning_rate, 5, transfer=True)
        loss, checkpoint = min((head, fine), key=lambda phase: phase[0])
    else:
        baseline = name == "Baseline_CNN"
        model = baseline_cnn(shape, classes) if baseline else improved_cnn(shape, classes, config.seed)
        loss, checkpoint = fit_phase(
            model, train, validation, run, "train",
            config.baseline_epochs if baseline else config.improved_epochs,
            config.head_learning_rate, 6 if baseline else 8, transfer=False,
        )

    shutil.copyfile(checkpoint, run / "model.keras")
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(config).items()}
    write_json(run / "model.json", {
        "model": name, "class_names": manifest["class_names"], "image_size": size,
        "parameters": model.count_params(), "selected_phase": checkpoint.stem,
        "validation_loss": loss, "settings": settings,
    })
    from .visualization import learning_curves

    learning_curves(run)
    LOGGER.info("Saved selected checkpoint and reports to %s", run)
    return run
