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
| `clip_json` | Frozen CLIP + logistic regression. Pass `model.json` from `python -m clip_baseline train`. |
| `clip_checkpoint` | Last-block fine-tuned CLIP + PyTorch logistic regression. Pass `last.pt` from `python -m clip_baseline.finetune train`. |
| `clip_svm` | Last-block fine-tuned CLIP + linear SVM. Pass `model.joblib` from `python -m clip_baseline.svm train` and its matching `last.pt` via `--clip-svm-checkpoint NAME=PATH`. |
| `legacy_joblib` | Pixel or ResNet model. Pass a saved sklearn bundle with `pipeline` and `metadata`. |

The SVM runner verifies the exact checkpoint hash saved with the head. Pair
each `clip_svm` name with its own checkpoint and load only trusted joblib files.

## Compare the three CLIP models

Run from the repository root. This example uses the reproduced last-block
checkpoint for both fine-tuned heads. Use the same checkpoint for a comparison
that varies only the head. Give every model a unique short name.

```powershell
python -m test_workflow `
  --test-dir path/to/test-set `
  --output outputs/test_comparison `
  --device auto `
  --model clip_frozen_logistic=clip_json=outputs/clip_baseline_full/model.json `
  --model clip_last_block_logistic=clip_checkpoint=outputs/clip_last_block_svm_encoder_seed42/last.pt `
  --model clip_last_block_svm=clip_svm=outputs/clip_last_block_svm_seed42/model.joblib `
  --clip-svm-checkpoint clip_last_block_svm=outputs/clip_last_block_svm_encoder_seed42/last.pt
```

To include a Pixel or ResNet SVM, add another `--model` argument, such as
`--model legacy_pixel_rbf=legacy_joblib=outputs/legacy_clip_aligned/pixel_rbf/model.joblib`.
Use the [CLIP reproduction commands](../clip_baseline/README.md#reproduce-last-block-fine-tuning-and-svm)
to create the last-block checkpoint and SVM bundle if needed.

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

The canonical view is the primary comparison. The other views show sensitivity
to the same paired preprocessing changes. Both logistic heads use their saved
sigmoid-score thresholds. CLIP, Pixel, and ResNet SVMs classify at raw margin
zero. Compare threshold metrics and AUROC across models because these scores
have different scales. The runner requires a fresh output directory.

This runner evaluates existing model bundles; it does not fit, select, or
retune models on the test set. Keep the test set separate from training and
validation data.
