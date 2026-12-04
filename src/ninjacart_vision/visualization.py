"""Save experiment figures without requiring a notebook or display server."""

import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .preprocessing import read_image


def save_figure(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure).print_figure(path, dpi=150, bbox_inches="tight")


def dataset_plots(root: Path, manifest: dict, destination: Path) -> None:
    classes = manifest["class_names"]
    figure = Figure(figsize=(9, 4), layout="constrained")
    ax = figure.subplots()
    positions = np.arange(len(classes))
    for index, (split, counts) in enumerate(manifest["counts"].items()):
        ax.bar(positions + (index - 1) * 0.25, [counts[name] for name in classes],
               width=0.25, label=split)
    ax.set(xticks=positions, xticklabels=classes, ylabel="Images", title="Class balance by split")
    ax.legend()
    save_figure(figure, destination / "class_balance.png")

    figure = Figure(figsize=(10, 3), layout="constrained")
    for label, ax in enumerate(figure.subplots(1, len(classes))):
        record = next(row for row in manifest["splits"]["train"] if row["label"] == label)
        ax.imshow(read_image(root / record["path"]))
        ax.set_title(classes[label])
        ax.axis("off")
    save_figure(figure, destination / "training_examples.png")


def learning_curves(run: Path) -> None:
    figure = Figure(figsize=(10, 4), layout="constrained")
    axes = figure.subplots(1, 2)
    for phase in ("train", "head", "fine_tune"):
        path = run / f"{phase}_history.csv"
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) + 1 for row in rows]
        for ax, metric in zip(axes, ("accuracy", "loss"), strict=True):
            for prefix, split in (("", "train"), ("val_", "validation")):
                ax.plot(epochs, [float(row[prefix + metric]) for row in rows],
                        label=f"{phase} / {split}")
            ax.set(xlabel="Epoch within phase", ylabel=metric.capitalize())
            ax.legend()
    save_figure(figure, run / "learning_curves.png")


def confusion_plot(matrix: np.ndarray, classes: tuple[str, ...], path: Path) -> None:
    figure = Figure(figsize=(7, 5), layout="constrained")
    ax = figure.subplots()
    image = ax.imshow(matrix, cmap="Blues")
    ticks = range(len(classes))
    ax.set(xticks=ticks, yticks=ticks, xticklabels=classes, yticklabels=classes,
           xlabel="Predicted class", ylabel="Actual class")
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black")
    figure.colorbar(image, ax=ax, label="Images")
    save_figure(figure, path)


def prediction_samples(root: Path, records: list[dict], predicted: np.ndarray,
                       classes: tuple[str, ...], path: Path, *, seed: int) -> None:
    figure = Figure(figsize=(12, 6), layout="constrained")
    selected = np.random.default_rng(seed).choice(len(records), min(8, len(records)), replace=False)
    for index, ax in enumerate(figure.subplots(2, 4).flat):
        ax.axis("off")
        if index < len(selected):
            record = records[selected[index]]
            label = predicted[selected[index]]
            ax.imshow(read_image(root / record["path"]))
            ax.set_title(f"{classes[record['label']]} / {classes[label]}",
                         color="darkgreen" if label == record["label"] else "firebrick")
    figure.suptitle("Actual / predicted")
    save_figure(figure, path)


def model_comparison(rows: list[dict], path: Path) -> None:
    figure = Figure(figsize=(9, max(3, len(rows) * 0.7)), layout="constrained")
    ax = figure.subplots()
    positions = np.arange(len(rows))
    ax.barh(positions - 0.16, [row["accuracy"] for row in rows], height=0.32, label="Accuracy")
    ax.barh(positions + 0.16, [row["macro_f1"] for row in rows], height=0.32, label="Macro F1")
    ax.set(yticks=positions, yticklabels=[row["run"] for row in rows], xlim=(0, 1))
    ax.invert_yaxis()
    ax.legend()
    save_figure(figure, path)
