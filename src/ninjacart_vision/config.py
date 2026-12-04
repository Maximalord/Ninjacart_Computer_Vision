"""Read and validate project settings from TOML."""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Config:
    dataset: Path
    manifest: Path
    runs: Path
    validation_fraction: float
    seed: int
    batch_size: int
    image_size: int
    head_learning_rate: float
    fine_tune_learning_rate: float
    baseline_epochs: int
    improved_epochs: int
    head_epochs: int
    fine_tune_epochs: int
    imagenet: bool

    @classmethod
    def load(cls, path: Path) -> "Config":
        path = path.resolve()
        with path.open("rb") as file:
            settings = tomllib.load(file)

        data = settings["data"]
        training = settings["training"].copy()
        runs = (path.parent / training.pop("runs_directory")).resolve()
        config = cls(
            dataset=(path.parent / data["directory"]).resolve(),
            manifest=(path.parent / data["manifest"]).resolve(),
            runs=runs,
            validation_fraction=data["validation_fraction"],
            **training,
        )
        if not 0 < config.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")
        for name in ("batch_size", "baseline_epochs", "improved_epochs", "head_epochs", "fine_tune_epochs"):
            if type(getattr(config, name)) is not int or getattr(config, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if type(config.image_size) is not int or config.image_size < 32:
            raise ValueError("image_size must be an integer of at least 32.")
        if not 0 <= config.seed < 2**32:
            raise ValueError("seed must be between 0 and 2**32 - 1.")
        if not 0 < config.fine_tune_learning_rate < config.head_learning_rate:
            raise ValueError("Expected positive learning rates with fine tuning below head training.")
        return config
