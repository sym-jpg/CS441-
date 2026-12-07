# Shared CLIP and legacy test evaluation

This small, flat folder provides one test-set runner for models produced by the
CLIP and legacy refactor workflows. It reads the same `AI/` and `real/` images
for every model and applies the five image views defined by
`clip_baseline/images.py`: `canonical`, `jpeg70`, `center_crop`, `lossless`, and
`jpeg_history`.

```text
test_workflow/
  __main__.py
  evaluate_test.py
  README.md
```

The input directory must contain JPEG or PNG files in both class folders. The
folder names are case-insensitive; nested image folders are allowed.

```text
path/to/test-set/
  AI/
  real/
```

## Model formats

Pass `--model` once for each model to evaluate. Supported model types:

| Type | Expected model file |
|---|---|
| `clip_json` | Frozen CLIP plus logistic regression bundle, such as `model.json` from `clip_baseline train` |
| `clip_checkpoint` | Fine-tuning checkpoint such as `last.pt` from `clip_baseline finetune` |
| `legacy_joblib` | Saved sklearn bundle with `pipeline` and `metadata`, for pixel or ResNet models |

The legacy models must be saved `.joblib` bundles. Metrics/config JSON files from
older result directories do not contain a fitted classifier and cannot be used
to make predictions.

## Run all models together

Run from the repository root. Add or remove `--model` arguments to compare the
model files you have. Give every model a unique short name.

```powershell
python -m test_workflow `
  --test-dir path/to/test-set `
  --output outputs/test_comparison `
  --device auto `
  --model clip_frozen=clip_json=outputs/clip_baseline_full/model.json `
  --model clip_last_block=clip_checkpoint=path/to/last.pt `
  --model legacy_pixel_rbf=legacy_joblib=path/to/pixel_rbf/model.joblib `
  --model legacy_resnet_rbf=legacy_joblib=path/to/resnet_rbf/model.joblib
```

The first CLIP embedding extraction uses the existing CLIP cache and may need to
download the pinned checkpoint. The legacy ResNet model uses the ImageNet V2
checkpoint through torchvision. Use `--device cpu` to avoid CUDA, or set
`--cache-dir` if the CLIP checkpoint is stored elsewhere.

## Outputs and comparison rules

`predictions.csv` contains one row per source image, model, and view. It records
stable `sample_id`, source path, true label, score, threshold, predicted label,
and view. `metrics.json` reports accuracy, balanced accuracy, AI precision,
recall and F1, AUROC, real false-positive rate, and the confusion matrix for
each model/view pair.

The canonical view is the primary comparison; the other views show sensitivity
to the same paired preprocessing changes. CLIP probabilities use the threshold
stored in the model. Legacy SVM decision scores use zero, their standard
classification boundary. Scores from different model families have different
scales, so compare threshold metrics and AUROC rather than comparing raw score
magnitudes. Output directories must be new; the runner refuses to overwrite.

This runner evaluates existing model bundles; it does not fit, select, or
retune models on the test set. Keep the test set separate from training and
validation data.
