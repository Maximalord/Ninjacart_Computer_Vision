# Implementation notes

The notebook remains the academic record. The standalone program uses the same four-class mapping, image preprocessing, model architectures, and validation-loss checkpoint rule. It stores newly generated results separately from the historical Colab results.

| Notebook source | Python implementation |
| --- | --- |
| Stage 1 folder discovery and label counts | `dataset.discover_dataset`, `dataset.scan_split` |
| Stage 2 image integrity, content hashes, and stratification | `dataset.prepare_dataset` |
| Stage 2 EXIF orientation, black padding and [0, 1] scaling | `preprocessing` |
| Stage 3 baseline and improved CNNs | `models.baseline_cnn`, `models.improved_cnn` |
| Stage 3 ImageNet backbones and original/supplementary augmentation | `models.transfer_model`, `augmentation` |
| Stage 3 callback and training logic | `callbacks`, `training` |
| Stages 4 and 5 metrics, comparison, and sample predictions | `evaluation`, `visualization` |
| Stage 5 single-image classification | `inference` |

`prepare` records file paths relative to the discovered data root, labels, dimensions, RGB hashes, and split membership. It reads test image hashes to remove exact train/test overlap, as the notebook did. It retains readable test duplicates for the official-split evaluation and reports how many were found. Rebuild the manifest if any dataset files change. The manifest records the data observed at preparation time.

`train` uses only train and validation batches and copies its input manifest into a unique run directory. It selects each phase checkpoint by validation loss. For transfer learning it reloads the best head before fine-tuning, freezes backbone batch normalization, and keeps the phase with the lower validation loss. To compare architectures before test evaluation, evaluate each on validation and compare validation macro F1. Reserve a new independent cohort for deployment decisions once the official test data have been used for retrospective comparisons.

`evaluate` uses the run's saved class map and image size through the same preprocessing used by `predict`. The similarity of preprocessing applies to the image path up to the model boundary. ImageNet normalization is embedded in the transfer model, where it is reused automatically on load. Evaluation reports and each image's probability vector are written to the run directory. Comparison requires identical manifest cohorts and uses the saved metrics.

The nominal default batch size, epoch limits, seeds, and learning rates match the notebook. Setting `imagenet = false` or lowering epoch limits is useful for a smoke test. Such a run represents different experiment settings. TensorFlow hardware and library differences can affect reproducibility. Web-scraped images, near-duplicates, and uncalibrated confidence remain limitations of both implementations.
