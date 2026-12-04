"""Regression tests for split integrity, preprocessing, and CLI preparation."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from ninjacart_vision.cli import main
from ninjacart_vision.config import Config
from ninjacart_vision.dataset import CLASS_NAMES
from ninjacart_vision.evaluation import compare_runs
from ninjacart_vision.preprocessing import preprocess_image

PROJECT = Path(__file__).resolve().parents[1]


class DatasetWorkflowTest(unittest.TestCase):
    def test_prepare_prevents_overlap_and_writes_inspectable_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            root = directory / "dataset" / "wrapper"
            for split in ("train", "test"):
                for label, name in enumerate(CLASS_NAMES):
                    folder = root / split / name
                    folder.mkdir(parents=True)
                    for index in range(8 if split == "train" else 2):
                        Image.new("RGB", (24, 12), (label * 40, index * 10, 10 if split == "train" else 20)).save(
                            folder / f"{index}.png"
                        )
            onion = root / "train" / "onion"
            test_onion = root / "test" / "onion"
            (onion / "same_as_test.png").write_bytes((test_onion / "0.png").read_bytes())
            (onion / "within_train.png").write_bytes((onion / "0.png").read_bytes())
            (onion / "broken.png").write_bytes(b"not a PNG")
            (root / "train" / "potato" / "conflict.png").write_bytes((onion / "1.png").read_bytes())

            config_path = directory / "test.toml"
            source = (PROJECT / "configs" / "default.toml").read_text(encoding="utf-8")
            config_path.write_text(
                source.replace("../data/raw/ninjacart_dataset", "dataset")
                .replace("../data/processed/manifest.json", "results/manifest.json"),
                encoding="utf-8",
            )
            self.assertEqual(main(["--config", str(config_path), "prepare"]), 0)
            config = Config.load(config_path)
            manifest = json.loads(config.manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest["class_names"], list(CLASS_NAMES))
            self.assertEqual(manifest["removed_training"], {
                "conflicting_train_labels": 2, "duplicate_training": 1, "train_test_overlap": 1,
            })
            self.assertEqual(len(manifest["unreadable"]), 1)
            self.assertTrue((config.manifest.parent / "figures" / "class_balance.png").is_file())
            self.assertTrue((config.manifest.parent / "figures" / "training_examples.png").is_file())
            for split, records in manifest["splits"].items():
                fingerprints = {record["image_hash"] for record in records}
                for name, other in manifest["splits"].items():
                    if split != name:
                        self.assertTrue(fingerprints.isdisjoint({row["image_hash"] for row in other}))

            pixels = preprocess_image(test_onion / "0.png", 32)
            self.assertEqual(pixels.shape, (32, 32, 3))
            self.assertEqual(float(pixels[0, 0].max()), 0.0)
            self.assertAlmostEqual(float(pixels[16, 16, 0]), 40 / 255)

    def test_compare_checks_cohort_and_sorts_by_macro_f1(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [root / "a", root / "b"]
            cohort = hashlib.sha256(b"fixture").hexdigest()
            for run, score in zip(runs, (0.7, 0.8), strict=True):
                destination = run / "evaluation" / "test"
                destination.mkdir(parents=True)
                (destination / "metrics.json").write_text(
                    json.dumps({"cohort_sha256": cohort, "macro_f1": score, "accuracy": score}),
                    encoding="utf-8",
                )
            compare_runs(runs, "test", root / "comparison")
            with (root / "comparison/model_comparison.csv").open(newline="", encoding="utf-8") as file:
                self.assertEqual([row["run"] for row in csv.DictReader(file)], ["b", "a"])
            (runs[1] / "evaluation/test/metrics.json").write_text(
                json.dumps({"cohort_sha256": "different", "macro_f1": 0.8, "accuracy": 0.8}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "same evaluation cohort"):
                compare_runs(runs, "test", root / "comparison")


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class ArchitectureTest(unittest.TestCase):
    def test_notebook_parameter_counts_without_imagenet_download(self):
        from tensorflow import keras
        from ninjacart_vision.models import baseline_cnn, improved_cnn, transfer_model

        shape = (224, 224, 3)
        self.assertEqual(baseline_cnn(shape, 4).count_params(), 12_938_948)
        self.assertEqual(improved_cnn(shape, 4, 42).count_params(), 1_208_932)
        for name, expected in {
            "VGG16": 14_781_264, "VGG19": 20_090_960, "ResNet50": 23_850_896,
            "MobileNetV2": 2_422_852, "MobileNet": 3_360_964,
        }.items():
            with self.subTest(name=name):
                keras.backend.clear_session()
                model, backbone = transfer_model(name, shape, 4, 42, imagenet=False)
                self.assertEqual(model.count_params(), expected)
                self.assertFalse(model.get_layer(backbone).trainable)


    def test_one_epoch_train_evaluate_and_predict(self):
        from dataclasses import replace

        from ninjacart_vision.dataset import prepare_dataset
        from ninjacart_vision.evaluation import evaluate_run
        from ninjacart_vision.inference import predict_image
        from ninjacart_vision.training import train_model

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            for split, offset in (("train", 0), ("test", 30)):
                for index, name in enumerate(CLASS_NAMES):
                    folder = dataset / split / name
                    folder.mkdir(parents=True)
                    for number in range(5 if split == "train" else 1):
                        color = (index * 50, number * 10, offset)
                        Image.new("RGB", (24, 12), color).save(folder / f"{number}.png")
            config = replace(
                Config.load(PROJECT / "configs" / "default.toml"),
                dataset=dataset, runs=root / "runs", image_size=32,
                batch_size=4, baseline_epochs=1, imagenet=False,
            )
            manifest = prepare_dataset(dataset, config.seed, config.validation_fraction)
            run = train_model(config, "Baseline_CNN", dataset, manifest)
            self.assertTrue((run / "model.keras").is_file())
            self.assertTrue((run / "learning_curves.png").is_file())
            metrics = evaluate_run(run, dataset, "test", batch_size=4)
            self.assertEqual(metrics["count"], 4)
            result = predict_image(run / "model.keras", dataset / "test" / "onion" / "0.png")
            self.assertIn(result["predicted_class"], CLASS_NAMES)
            self.assertAlmostEqual(sum(result["class_probabilities"].values()), 1.0, places=5)
