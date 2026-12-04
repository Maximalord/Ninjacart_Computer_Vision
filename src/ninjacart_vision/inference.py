"""Load a Keras checkpoint and classify images with the training preprocessing contract."""

import json
from pathlib import Path

from .dataset import CLASS_NAMES
from .preprocessing import preprocess_image


def load_classifier(checkpoint: Path) -> tuple:
    from tensorflow import keras

    if not checkpoint.is_file() or checkpoint.suffix != ".keras":
        raise ValueError(f"Expected a saved .keras model: {checkpoint}")
    model = keras.models.load_model(checkpoint, compile=False)
    metadata_path = checkpoint.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    class_names = tuple(metadata.get("class_names", CLASS_NAMES))
    _, height, width, channels = model.input_shape
    if height is None or height != width or channels != 3:
        raise ValueError("Expected one fixed, square RGB image input.")
    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model output does not match the class mapping.")
    if metadata.get("image_size", height) != height:
        raise ValueError("Model metadata image size does not match its input.")
    return model, height, class_names


def predict_image(checkpoint: Path, image: Path, threshold: float = 0.80) -> dict:
    """Return a class, confidence, and accept/review decision for one image."""
    if not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")
    model, size, class_names = load_classifier(checkpoint)
    probabilities = model(preprocess_image(image, size)[None, ...], training=False).numpy()[0]
    if not all(0.0 <= float(p) <= 1.0 for p in probabilities):
        raise ValueError("Model did not return valid class probabilities.")
    label = int(probabilities.argmax())
    confidence = float(probabilities[label])
    class_name = class_names[label]
    if confidence < threshold:
        decision = "manual_review"
    elif class_name == "indian market":
        decision = "reject_market"
    else:
        decision = "accept_produce"
    return {
        "predicted_class": class_name, "confidence": confidence, "decision": decision,
        "class_probabilities": dict(zip(class_names, map(float, probabilities), strict=True)),
    }
