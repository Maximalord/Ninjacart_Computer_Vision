"""Discover, audit, deduplicate and split the assignment dataset."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

from .preprocessing import read_image

CLASS_NAMES = ("indian market", "onion", "potato", "tomato")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def discover_dataset(directory: Path) -> tuple[Path, dict[str, Path]]:
    """Locate a single dataset root with train and test siblings."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    matches = []
    for root in (directory, *sorted(path for path in directory.rglob("*") if path.is_dir())):
        subdirs = {path.name.lower(): path for path in root.iterdir() if path.is_dir()}
        if {"train", "test"} <= subdirs.keys():
            matches.append((root, subdirs))
    if len(matches) != 1:
        raise ValueError(f"Expected one directory with train and test folders inside {directory}.")
    return matches[0]


def scan_split(root: Path, directory: Path) -> tuple[list[dict], list[dict]]:
    """Read image dimensions and hash decoded RGB pixels for exact duplicate detection."""
    folders = {p.name.lower(): p for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if folders.keys() != set(CLASS_NAMES):
        raise ValueError(f"Expected class folders {CLASS_NAMES} in {directory}.")
    records, unreadable = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        folder = folders[class_name]
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS or path.name.startswith("."):
                continue
            relative_path = path.relative_to(root).as_posix()
            try:
                pixels = read_image(path)
                width, height = pixels.size
                digest = hashlib.sha256(f"{width}x{height}:".encode() + pixels.tobytes()).hexdigest()
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                unreadable.append({"path": relative_path, "error": str(error)})
                continue
            records.append({
                "path": relative_path, "label": label, "image_hash": digest,
                "width": width, "height": height,
            })
    return records, unreadable


def prepare_dataset(directory: Path, seed: int, validation_fraction: float) -> dict:
    """Make leakage-checked train and validation lists while retaining the official test split."""
    root, folders = discover_dataset(directory)
    training, unreadable_train = scan_split(root, folders["train"])
    test, unreadable_test = scan_split(root, folders["test"])
    labels_by_hash = defaultdict(set)
    for record in training:
        labels_by_hash[record["image_hash"]].add(record["label"])
    conflicts = {digest for digest, labels in labels_by_hash.items() if len(labels) > 1}
    test_hashes = {record["image_hash"] for record in test}
    kept, seen = [], set()
    rejected = Counter()
    for record in training:
        digest = record["image_hash"]
        if digest in conflicts:
            rejected["conflicting_train_labels"] += 1
        elif digest in test_hashes:
            rejected["train_test_overlap"] += 1
        elif digest in seen:
            rejected["duplicate_training"] += 1
        else:
            kept.append(record)
            seen.add(digest)

    labels = [record["label"] for record in kept]
    if set(labels) != set(range(len(CLASS_NAMES))):
        raise ValueError("Cleaned training data must contain every class.")
    if {record["label"] for record in test} != set(range(len(CLASS_NAMES))):
        raise ValueError("The test set must contain a readable image in every class.")
    train, validation = train_test_split(
        kept, test_size=validation_fraction, random_state=seed, stratify=labels
    )
    splits = {"train": train, "validation": validation, "test": test}
    if any({record["label"] for record in records} != set(range(len(CLASS_NAMES)))
           for records in splits.values()):
        raise ValueError("Each split must contain all four classes. Check class counts and validation_fraction.")
    return {
        "schema_version": 1,
        "class_names": list(CLASS_NAMES),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "splits": splits,
        "counts": {
            name: {label: sum(row["label"] == index for row in rows)
                   for index, label in enumerate(CLASS_NAMES)}
            for name, rows in splits.items()
        },
        "removed_training": dict(rejected),
        "test_exact_duplicates": len(test) - len(test_hashes),
        "unreadable": unreadable_train + unreadable_test,
    }


def write_json(path: Path, data: dict | list) -> None:
    """Write a UTF-8 JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
