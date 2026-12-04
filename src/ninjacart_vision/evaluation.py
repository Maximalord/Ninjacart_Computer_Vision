"""Evaluate a saved model and compare completed runs on the same test cohort."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, precision_score,
    recall_score,
)

from .dataset import write_json
from .inference import load_classifier
from .preprocessing import image_batches
from .visualization import confusion_plot, model_comparison, prediction_samples


def evaluate_run(run: Path, root: Path, split: str, batch_size: int) -> dict:
    """Evaluate a completed run using the manifest snapshot taken before training."""
    metadata = json.loads((run / "model.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    model, size, classes = load_classifier(run / "model.keras")
    if tuple(manifest["class_names"]) != classes:
        raise ValueError("The saved checkpoint and manifest declare different classes.")
    records = manifest["splits"][split]
    batches = image_batches(root, records, size, batch_size, manifest["seed"])
    probabilities = model.predict(batches, verbose=0)
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Model returned non-finite predictions.")
    predicted = probabilities.argmax(axis=1)
    actual = np.array([row["label"] for row in records])
    labels = list(range(len(classes)))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    report = classification_report(
        actual, predicted, labels=labels, target_names=classes, zero_division=0, output_dict=True
    )
    # Compare runs by image identity, labels, and multiplicity, independent of row order.
    cohort = sorted((row["path"], row["image_hash"], row["label"]) for row in records)
    metrics = {
        "model": metadata["model"], "split": split, "count": len(records),
        "cohort_sha256": hashlib.sha256(json.dumps(cohort).encode()).hexdigest(),
        "accuracy": accuracy_score(actual, predicted),
        "macro_precision": precision_score(actual, predicted, average="macro", zero_division=0),
        "macro_recall": recall_score(actual, predicted, average="macro", zero_division=0),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "weighted_f1": f1_score(actual, predicted, average="weighted", zero_division=0),
        "parameters": metadata["parameters"],
    }
    destination = run / "evaluation" / split
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "actual", "predicted", "confidence", "correct",
                         *(f"probability_{name}" for name in classes)])
        for row, target, probabilities_row in zip(records, predicted, probabilities, strict=True):
            writer.writerow([row["path"], classes[row["label"]], classes[target],
                             probabilities_row[target], target == row["label"], *probabilities_row])

    with (destination / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual", *classes])
        writer.writerows((name, *row) for name, row in zip(classes, matrix, strict=True))

    write_json(destination / "classification_report.json", report)
    confusion_plot(matrix, classes, destination / "confusion_matrix.png")
    prediction_samples(root, records, predicted, classes, destination / "prediction_samples.png",
                       seed=manifest["seed"])
    write_json(destination / "metrics.json", metrics)
    return metrics


def compare_runs(runs: list[Path], split: str, destination: Path) -> None:
    """Save a retrospective comparison of runs evaluated on an identical cohort."""
    rows = [
        json.loads((run / "evaluation" / split / "metrics.json").read_text(encoding="utf-8"))
        for run in runs
    ]
    if not rows or len({row["cohort_sha256"] for row in rows}) != 1:
        raise ValueError("All runs must use the same evaluation cohort.")
    output = [{"run": run.name, **row}
              for run, row in zip(runs, rows, strict=True)]
    output.sort(key=lambda row: row["macro_f1"], reverse=True)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "model_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    model_comparison(output, destination / "model_comparison.png")
