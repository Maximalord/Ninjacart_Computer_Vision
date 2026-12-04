"""Command-line entry point for the independent experiment workflow."""

import argparse
import json
import logging
from pathlib import Path

MODEL_NAMES = ("Baseline_CNN", "Improved_CNN", "VGG16", "ResNet50", "MobileNetV2", "VGG19", "MobileNet")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Ninjacart image classification experiments")
    cli.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Audit images, split the data, and save EDA plots.")
    train = commands.add_parser("train", help="Train a model using a prepared manifest.")
    train.add_argument("--model", required=True, choices=MODEL_NAMES)
    evaluate = commands.add_parser("evaluate", help="Evaluate a completed training run.")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    predict = commands.add_parser("predict", help="Predict one image with a saved .keras model.")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--threshold", type=float, default=0.80)
    compare = commands.add_parser("compare", help="Compare runs already evaluated on the same split.")
    compare.add_argument("--runs", type=Path, nargs="+", required=True)
    compare.add_argument("--split", choices=("validation", "test"), default="test")
    compare.add_argument("--output", type=Path, required=True)
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        if args.command == "predict":
            from .inference import predict_image

            print(json.dumps(predict_image(args.model, args.image, args.threshold), indent=2))
            return 0

        if args.command == "compare":
            from .evaluation import compare_runs

            compare_runs(args.runs, args.split, args.output)
            return 0

        from .config import Config
        from .dataset import discover_dataset, prepare_dataset, write_json

        settings = Config.load(args.config)
        root, _ = discover_dataset(settings.dataset)
        if args.command == "prepare":
            from .visualization import dataset_plots

            manifest = prepare_dataset(root, settings.seed, settings.validation_fraction)
            dataset_plots(root, manifest, settings.manifest.parent / "figures")
            write_json(settings.manifest, manifest)
            print(settings.manifest)
        elif args.command == "train":
            from .training import train_model

            manifest = json.loads(settings.manifest.read_text(encoding="utf-8"))
            if (manifest["schema_version"] != 1 or manifest["seed"] != settings.seed
                    or manifest["validation_fraction"] != settings.validation_fraction):
                raise ValueError("Manifest and configuration differ. Run prepare again.")
            print(train_model(settings, args.model, root, manifest))
        else:
            from .evaluation import evaluate_run

            metrics = evaluate_run(args.run, root, args.split, settings.batch_size)
            print(json.dumps(metrics, indent=2))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, TypeError) as error:
        cli.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
