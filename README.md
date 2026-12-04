# Ninjacart Computer Vision Classification

An end-to-end TensorFlow case study for classifying onions, potatoes, tomatoes, and Indian Market scenes. The market class acts as a rejection category for images outside the three produce classes.

[Open the complete notebook](notebooks/Ninjacart_Review_Ready.ipynb) | [Compare all seven models](#training-and-evaluation) | [Reproduce a run](#reproduce-a-run)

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

## Reproduce a run

1. Open this directory in VS Code with the Python and Jupyter extensions. Use an existing compatible environment or create a Python 3.12 virtual environment and install the project dependencies.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   On Linux or macOS use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`. Select that interpreter as the notebook kernel. The requirements pin the recorded TensorFlow and pandas versions and constrain the other direct dependencies. The saved run reported TensorFlow 2.21.0, NumPy 2.4.6, and pandas 2.2.3 on a Colab GPU. Native Windows uses TensorFlow on CPU. For a supported Windows GPU setup, consult the [TensorFlow installation guide](https://www.tensorflow.org/install/pip).

2. Place an existing ZIP at `data/raw/ninjacart_dataset.zip`, or set `NINJACART_DATASET_DIR` to an extracted directory containing `train/` and `test/`, directly or within a wrapper folder. The notebook reads an external extracted directory in place. A new extraction from the ZIP goes to `data/raw/ninjacart_dataset/`. If both are absent, set `NINJACART_DOWNLOAD_DATASET=1` in the kernel environment only when you intend to download the archive (approximately 263 MiB in the recorded run).

3. Start from the project root or `notebooks/` and open the notebook. For Colab, make the project directory available to the runtime and set `NINJACART_PROJECT_ROOT` to its mounted path, for example with `import os; os.environ["NINJACART_PROJECT_ROOT"] = "/content/Ninjacart_Computer_Vision"` before the first code cell. Relative overrides resolve from the kernel's working directory. Install any missing requirements in the active runtime before running Stage 1.

4. Review the saved results without execution. To regenerate results, run Stages 1 and 2 first and check the class counts and split assertions. The reconstructed Stage 2 cleaning cell is required for a fresh session. Continue through the original CNN and transfer experiments, then the Stage 3 supplementary tasks, Stage 4 expanded comparison, and Stage 5 historical VGG16 evaluation. Training the transfer models can fetch ImageNet weights if the Keras cache is empty. Later evaluation and export cells need the checkpoints, results, and in-memory state produced by their upstream cells. Run sequentially in a single kernel and archive any prior run outputs before rerunning, since fixed artifact filenames are reused.

## Project layout and artifacts

```text
Ninjacart_Computer_Vision/
├── .gitignore
├── .vscode/settings.json
├── README.md
├── requirements.txt
├── backups/Ninjacart_Review_Ready.ipynb
├── notebooks/Ninjacart_Review_Ready.ipynb
├── docs/vgg16-test-confusion-matrix.png
└── data/raw/
```

The run creates the remaining directories as needed.

| Location | Contents |
| --- | --- |
| `data/processed/` | Split metadata, image dimensions, and pipeline validation CSVs |
| `models/checkpoints/` | Validation-loss checkpoints by model or transfer phase |
| `models/trained/` | Selected reusable Keras models, original VGG16 export model, and supplementary recommendation |
| `outputs/figures/` | EDA, learning curves, confusion matrices, and prediction figures |
| `outputs/metrics/` | Evaluation summaries, classification reports, numeric matrices, comparisons, and JSON configuration |
| `outputs/predictions/` | Validation and test prediction records and error samples |
| `outputs/training_history/` | Per-epoch training and validation accuracy and loss |
| `outputs/reports/` | Supplementary summary and final VGG16 evaluation report |
| `logs/tensorboard/` | TensorBoard event files |
| `exports/` | Stage 5 VGG16 model bundle, inference script, report and ZIP archive |

The dataset, weights, and files from the earlier Colab exports were absent from the workspace. The notebook displays those earlier results inline. External artifacts require execution, or the corresponding original files from Colab. Review generated CSVs and JSON before sharing because they can include local paths.

To recover the exact source notebook, copy `backups/Ninjacart_Review_Ready.ipynb` to a separate location. Its SHA-256 is `817066cc0ff51a3da999b148e297d77d83f3cf57f11803f142f8258f2b1f0007`. The local backup is excluded from version control to avoid tracking a duplicate of the assignment.

## Limitations

The reconstructed preprocessing cell must be checked against the actual archive on a fresh run. Seeds help reproduce the split, but hardware, TensorFlow kernels, and dependency versions can affect training results. The expanded test comparisons are retrospective. Near-duplicates and web-image bias can affect generalization, and softmax confidence is uncalibrated. This classifier assumes one image label from four fixed classes. A deployment decision requires independent operational images, with particular attention to onion–potato confusion and market rejection.
