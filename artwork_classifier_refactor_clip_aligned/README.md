# CLIP-aligned legacy training

For the final report, see the [revised baseline results](../results/baselines_replacement_seed42/README.md).
That run reused this module's feature extraction and fitting functions with
the revised 800/200 split and a separate 200-image test set.

The command below uses the original official split with inpainting.
See [validation results](RESULTS.md) for that run's metrics,
preprocessing sensitivity, comparison context, and limitations.

This folder is the first of two separate workflows. It retrains the legacy
pixel and frozen ResNet classifiers using the original legacy fitting logic,
while aligning image preprocessing to `clip_baseline`. Its entry point is kept
flat, like the CLIP baseline.

```text
artwork_classifier_refactor_clip_aligned/
  __init__.py
  __main__.py
  train.py
  README.md
```

## Run

Run from the repository root with the approved manifest and split:

```powershell
python -m artwork_classifier_refactor_clip_aligned `
  --output outputs/legacy_clip_aligned `
  --device auto
```

It trains the legacy model families with the existing selected settings:

| Family | Features | Classifier |
|---|---|---|
| `pixel_baseline` | CLIP-view pixels resized to 64x64 | PCA 100 + linear SVM |
| `pixel_rbf` | CLIP-view pixels resized to 64x64 | PCA 50 + RBF SVM |
| `resnet_linear` | Frozen ImageNet ResNet50 embeddings | StandardScaler + linear SVM |
| `resnet_rbf` | Frozen ImageNet ResNet50 embeddings | StandardScaler + RBF SVM |

Each original training image contributes one training row, with no sample
weights or view augmentation, as in the legacy training code. The input uses the
CLIP baseline's `canonical` view, then the existing legacy feature extractor:
64x64 Lanczos pixels for pixel models, or the frozen ImageNet ResNet50 transform
for ResNet models. Validation uses the same five views as CLIP, including
`lossless`, to expose sensitivity to the aligned preprocessing variants.

Use `--families pixel_rbf resnet_rbf` to run only selected families. The command
checks the official split and image hashes, and refuses to overwrite the output
directory.

Each model directory contains a fitted `model.joblib`, validation
`predictions.csv`, and per-view `metrics.json`. The root `run.json` records the
split/manifest hashes, views, fitting policy, and feature configuration. These
`model.joblib` bundles are accepted by the separate [`test_workflow`](../test_workflow/README.md)
runner for future independent test sets.
