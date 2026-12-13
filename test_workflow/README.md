# Shared CLIP and legacy test evaluation

This small, flat folder provides one test-set runner for models produced by the
CLIP and legacy refactor workflows. It reads the same labeled images for every
model and applies the five image views defined by
`clip_baseline/images.py`: `canonical`, `jpeg70`, `center_crop`, `lossless`, and
`jpeg_history`.

```text
test_workflow/
  __main__.py
  evaluate_test.py
  README.md
```

Place the team's independent test images under `data/raw/independent_test/`.
The runner accepts JPEG, PNG, WebP, and AVIF. Use a Pillow build with AVIF
decoding for AVIF inputs. Folder names are case-insensitive, and nested image
folders are allowed.

```text
data/raw/independent_test/
  AI/          # label 1, 100 images
  real/        # label 0, 100 images
```

The final report uses the two folders above. The runner also includes
`inpainting/` as label 1 if present. The earlier test used 87 AI, 13
inpainting and 100 real images. Keep that collection separate.

## Evaluate the final report CLIP models

From the repository root, use the three saved models from the
[revised run](../results/clip_replacement_seed42/README.md#files-and-reproduction).
The example assumes the original local run name. If you reproduced the run,
change `$run` to its output directory. Choose a fresh evaluation directory.

```powershell
$run = 'outputs/clip_replacement_seed42'
python -m test_workflow `
  --test-dir data/raw/independent_test `
  --output outputs/clip_replacement_recheck `
  --device cpu --batch-size 8 `
  --model "frozen_logistic=clip_json=$run/frozen_logistic/model.json" `
  --model "last_logistic=clip_checkpoint=$run/last_logistic/last.pt" `
  --model "last_svm=clip_svm=$run/last_svm/model.joblib" `
  --clip-svm-checkpoint "last_svm=$run/last_logistic/last.pt"
```

This produces 3,000 test predictions across five views. The [three revised
baselines](../results/baselines_replacement_seed42/README.md) were evaluated
separately on the same images using the canonical view only.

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

## Compare the five models

This example uses the **original** models. To reproduce the historical
scores, supply the original three-folder collection at the test path.

Run from the repository root. This example compares all three CLIP models and
the two CLIP-aligned RBF SVMs. The two fine-tuned heads share the reproduced
last-block encoder. Give each model a unique short name.

```powershell
python -m test_workflow `
  --test-dir data/raw/independent_test `
  --output outputs/test_comparison `
  --device auto `
  --model clip_frozen_logistic=clip_json=outputs/clip_baseline_full/model.json `
  --model clip_last_block_logistic=clip_checkpoint=outputs/clip_last_block_svm_encoder_seed42/last.pt `
  --model clip_last_block_svm=clip_svm=outputs/clip_last_block_svm_seed42/model.joblib `
  --clip-svm-checkpoint clip_last_block_svm=outputs/clip_last_block_svm_encoder_seed42/last.pt `
  --model pixel_rbf=legacy_joblib=outputs/legacy_clip_aligned/pixel_rbf/model.joblib `
  --model resnet_rbf=legacy_joblib=outputs/legacy_clip_aligned/resnet_rbf/model.joblib
```

Use the [CLIP reproduction commands](../clip_baseline/README.md#reproduce-last-block-fine-tuning-and-svm)
to create the last-block checkpoint and SVM bundle if needed. The
[aligned legacy training workflow](../artwork_classifier_refactor_clip_aligned/README.md#run)
can recreate the Pixel and ResNet bundles with `--families pixel_rbf resnet_rbf`.

The first CLIP embedding extraction uses the existing CLIP cache and may need to
download the pinned checkpoint. The legacy ResNet model uses the ImageNet V2
checkpoint through torchvision. Use `--device cpu` to avoid CUDA, or set
`--cache-dir` if the CLIP checkpoint is stored elsewhere.

## Outputs and comparison rules

`labels.csv` records one label per source image, with its ID, relative path,
source folder, and binary class. `predictions.csv` adds the score, threshold,
and predicted label for each model and view. `metrics.json` reports accuracy,
balanced accuracy, AI precision, recall and F1, AUROC, real false-positive
rate, and the confusion matrix for each model/view pair. The source-folder
breakdown reports AI recall separately for `AI/` and `inpainting/`, and a
false-positive rate for `real/`.

The canonical view is the primary comparison. The other views show sensitivity
to the same paired preprocessing changes. Both logistic heads use their saved
sigmoid-score thresholds. CLIP, Pixel, and ResNet SVMs classify at raw margin
zero. Compare threshold metrics and AUROC across models because these scores
have different scales. The runner requires a fresh output directory.

This runner evaluates existing model bundles; it does not fit, select, or
retune models on the test set. Keep the test set separate from training and
validation data.
