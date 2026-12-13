# Pixel and ResNet50 baselines for the final report

These CPU runs use the same [dataset](../clip_replacement_seed42/dataset.csv),
[seed-42 split](../clip_replacement_seed42/split_seed42.csv) and
[independent images](../clip_replacement_seed42/test_verification.csv) as
the [three CLIP runs](../clip_replacement_seed42/README.md). The development
set contains 500 human and 500 text-to-image illustrations. Training used
400 per class, validation used 100 per class, and the independent test used
100 additional images per class.

| CSV model ID | Features and classifier | Validation accuracy | Test accuracy | Test AI recall | Test human FPR | Test ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `pixel_baseline` | PCA100 + linear SVM | 66.0% | 49.5% | 47% | 48% | 0.5015 |
| `pixel_rbf` | PCA50 + RBF SVM | 66.5% | 53.0% | 51% | 45% | 0.5707 |
| `resnet_rbf` | Frozen ResNet50 + RBF SVM | 87.0% | 54.0% | 25% | 17% | 0.6371 |

[Comparison](comparison.csv) contains one row per model and split, with AI
as the positive class. [Predictions](predictions.csv) contains 1,200 rows
(3 models × 2 splits × 200 images). Match rows to the CLIP predictions by
`split`, `sample_id` and `view=canonical`. A nonnegative SVM margin predicts AI.

## Fitting and evaluation

Each image contributed one full-image JPEG Q90 view. We used the
[aligned feature and training functions](../../artwork_classifier_refactor_clip_aligned/train.py)
with the revised manifest and split. The aligned module's standalone CLI
defaults to the older official experiment with inpainting.

- Pixel models use 64 × 64 Lanczos RGB pixels divided by 255. PCA uses
  randomized SVD with seed 42. The RBF kernel uses gamma 0.001.
- ResNet50 uses the frozen ImageNet V2 weights and their evaluation transform.
  We standardized 2,048 features and used the RBF kernel with gamma set to
  `scale`.
- All SVMs use C=1. PCA, scaling and classifiers were fitted on training
  data only. We used batch size 16 for extraction and one thread for fitting.

These are separate fits from the [Q90/Q75 validation study](../../experiments/JPEG_QUALITY.md).
For example, the linear model scored 66.0% here and 65.5% in that study.
This directory contains metrics and predictions. The fitted baseline bundles
were not saved for this run.
