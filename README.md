# Ninjacart Computer Vision Classification

An end-to-end TensorFlow case study for classifying onions, potatoes, tomatoes, and Indian Market scenes. The market class acts as a rejection category for images outside the three produce classes.

[Run the Python project](#run-the-python-project) | [Compare all seven models](#training-and-evaluation) | [Open the academic notebook](notebooks/Ninjacart_Review_Ready.ipynb)

## Results at a glance

| Result | What the saved experiment showed |
| --- | --- |
| **94.30% test accuracy** | VGG16 classified 331 of 351 images correctly and led the retrospective test comparison. |
| **0.9874 validation macro F1** | MobileNet led the expanded validation comparison and reached 89.74% on the test set. |
| **93.45% test accuracy with 2.42M parameters** | MobileNetV2 came within 0.85 percentage points of VGG16's observed test accuracy. |
| **92.59% market-image recall** | VGG16 identified 75 of 81 market scenes. Onion and potato confusion accounted for 13 of its 20 test errors. |

![VGG16 test confusion matrices for market, onion, potato, and tomato](docs/vgg16-test-confusion-matrix.png)

The experiment compares two CNNs trained from scratch with five ImageNet backbones. It uses image-content hashes to remove exact train/test overlap, measures the effect of augmentation, and evaluates latency and confidence alongside classification accuracy. The saved results come from the original Colab experiments. The notebook includes the full assignment and the earlier five-model evaluation.

## Dataset and preprocessing

The assignment uses its [Google Drive dataset archive](https://drive.google.com/uc?id=1clZX-lV_MLxKHSyeyTheX5OCQtNCUcqT). The original run reported 3,486 web-scraped images. Alphabetical folder order defines the numeric labels.

| Label | Class | Original train | Official test |
| --- | --- | ---: | ---: |
| 0 | indian market | 599 | 81 |
| 1 | onion | 849 | 83 |
| 2 | potato | 898 | 81 |
| 3 | tomato | 789 | 106 |
| | Total | 3,135 | 351 |

The test counts for onion and potato differ from the counts quoted in the business case. The notebook reports the observed counts. It explores class distribution and image dimensions, checks for unreadable files, and hashes decoded, EXIF-corrected RGB pixels to identify exact duplicates. Training records with conflicting labels or overlap with the official test set are excluded, and exact training duplicates are collapsed. A stratified 80:20 split with seed 42 is expected to yield 2,473 training and 619 validation images. The official test set retains 351 images.

The input pipeline corrects EXIF orientation, converts images to RGB, pads and resizes to 224 × 224 while preserving aspect ratio, and scales pixels to [0, 1]. It uses TensorFlow datasets and batches of 32. The transfer-learning models apply the preprocessing specific to their backbone.

## Training and evaluation

The baseline CNN trains from scratch. The improved CNN uses augmentation, batch normalization, dropout, and regularization. The five transfer architectures are VGG16, ResNet50, MobileNetV2, VGG19, and MobileNet. Their workflow trains a classification head with a frozen ImageNet backbone, then fine-tunes selected layers at a lower learning rate. The notebook retains the original Adam settings, epoch limits, and callbacks, including validation-loss checkpointing, early stopping, learning-rate reduction, TensorBoard, and CSV logging.

The notebook evaluates selected checkpoints using validation and test accuracy, precision, recall, F1, and confusion matrices. The original VGG16 evaluation also covers ROC-AUC, market-image rejection, prediction confidence, duplicate sensitivity, and inference latency.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| MobileNet | 98.71% | 0.9874 | 89.74% | 0.8929 |
| VGG16 | 98.38% | 0.9848 | 94.30% | 0.9396 |
| MobileNetV2 | 98.38% | 0.9844 | 93.45% | 0.9307 |
| VGG19 | 97.90% | 0.9797 | 92.59% | 0.9214 |
| ResNet50 | 97.90% | 0.9794 | 90.60% | 0.9017 |
| Improved CNN | 91.44% | 0.9169 | 85.75% | 0.8456 |
| Baseline CNN | 85.62% | 0.8585 | 76.64% | 0.7489 |

MobileNet led the expanded validation comparison by macro F1. VGG16 was selected in the original experiment and had the highest observed accuracy in the retrospective seven-model test comparison. It correctly classified 331 of 351 images, with macro ROC-AUC 0.9926, weighted F1 0.9436, and market recall 92.59%. Its 348-image unique-content test subset achieved 94.54% accuracy. MobileNetV2 reached 93.45% test accuracy with 2.42 million parameters.

## Run the Python project

The installable package provides a CLI for data preparation, training, evaluation, and inference. The notebook is the supporting research and academic deliverable. All commands below run from the repository root.

### Set up Python and the dataset

Use a 64-bit Python 3.12 environment. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, use `.\.venv\Scripts\ninjacart-vision.exe` directly. On Linux or macOS, create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate`, then run `python -m pip install -e .`. Consult the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for platform support and GPU setup.

Extract the assignment ZIP to `data/raw/ninjacart_dataset/`, or copy `configs/default.toml` and set `[data].directory` to an existing extraction. The CLI looks for `train/` and `test/` inside that directory or inside a wrapper folder. Configuration paths resolve relative to the TOML file. Select a different configuration with `ninjacart-vision --config path/to/experiment.toml <command>`.

### Prepare, train, evaluate, and predict

```text
ninjacart-vision prepare
ninjacart-vision train --model Baseline_CNN
ninjacart-vision evaluate --run artifacts/runs/<run-id> --split validation
ninjacart-vision evaluate --run artifacts/runs/<run-id> --split test
ninjacart-vision predict --model artifacts/runs/<run-id>/model.keras --image path/to/photo.jpg
```

Use the run directory printed by `train` in place of `artifacts/runs/<run-id>`. All seven architectures are available through `train --help`. Transfer models use ImageNet initialization by default, which may download weights on the first run. To exercise the pipeline cheaply, use a separate TOML file with fewer epochs and `imagenet = false`.

After evaluating multiple runs on validation, compare them on the same cohort before selecting a model for test evaluation.

```text
ninjacart-vision compare --runs artifacts/runs/<run-a> artifacts/runs/<run-b> --split validation --output artifacts/validation-comparison
```

| Location | Contents |
| --- | --- |
| `configs/default.toml` | Dataset paths, seed, batch size, image size, learning rates, and epoch limits |
| `src/ninjacart_vision/` | Installable Python implementation |
| `data/processed/` | Split manifest, image integrity and duplicate counts, and EDA charts |
| `artifacts/runs/<run-id>/` | Manifest snapshot, phase checkpoints, selected Keras model, TensorBoard logs, and learning curves |
| `artifacts/runs/<run-id>/evaluation/<split>/` | Classification report, confusion matrix, metrics, per-image predictions, and sample figures |
| `tests/` | Fixture-based workflow tests and TensorFlow architecture/smoke tests |

The dataset and historical Colab checkpoints are not bundled. The saved performance in this README comes from the notebook. Fresh artifact generation requires the assignment dataset or a compatible four-class dataset. The standalone tests use synthetic inputs and never fetch ImageNet weights.

```text
python -m unittest discover -s tests -v
```

See the [implementation notes](docs/pipeline.md) for the source-to-module map and rules for data splitting and checkpoint selection.

## Academic notebook

The [notebook](notebooks/Ninjacart_Review_Ready.ipynb) contains the original assignment code and saved figures. For notebook execution, install the separate `requirements.txt` into a compatible kernel and use the original assignment ZIP or set `NINJACART_DATASET_DIR`. Its Stage 2 reconstruction requires checking the split assertions against the real data. The local byte-for-byte pre-organization backup is in `backups/Ninjacart_Review_Ready.ipynb` and is excluded from Git.

## Limitations

The reconstructed preprocessing cell must be checked against the actual archive on a fresh run. Seeds help reproduce the split, but hardware, TensorFlow kernels, and dependency versions can affect training results. The expanded test comparisons are retrospective. Near-duplicates and web-image bias can affect generalization, and softmax confidence is uncalibrated. This classifier assumes one image label from four fixed classes. A deployment decision requires independent operational images, with particular attention to onion–potato confusion and market rejection.
