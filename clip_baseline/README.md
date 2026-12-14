# CLIP artwork classification

## Final report experiment

The [revised experiment](../results/clip_replacement_seed42/README.md) uses
500 human and 500 text-to-image illustrations. Its 800 training and 200
validation images exclude inpainting. The independent test uses 100 images
from each of `AI/` and `real/`.

| CLIP model | Validation accuracy | Test accuracy | Test AI recall | Test human FPR | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen + logistic | 92.5% | 72.0% | 58% | 14% | 0.8162 |
| Last block + logistic | 97.5% | 72.0% | 48% | 4% | 0.8364 |
| Last block + linear SVM | 97.5% | 72.0% | 48% | 4% | 0.8534 |

Use the [revised run instructions](../results/clip_replacement_seed42/README.md#files-and-reproduction)
to train the models. The SVM uses the encoder from the fifth epoch of
last-block logistic training. See the [six-model comparison](../README.md#final-report-results)
for the pixel and ResNet50 baselines.

## Original experiment with inpainting

The remaining sections describe the original official split, commands and results.

A frozen OpenAI CLIP ViT-B/32 image encoder and a logistic regression head achieved
**75.50% accuracy and balanced accuracy** and **0.8150 AUROC** on 200 official
validation images. Human artwork (`real`) is label 0. AI inpainting
(`inpainting`) and AI text-to-image (`text2image`) are both label 1.

## Official dataset and provenance

The CLIP and ResNet50 experiments use the same AniPrO manifest and the official
seed 42 split approved on November 23, 2026. The training and validation
partitions share zero sample IDs, source IDs, leakage groups, or image SHA-256
hashes. [Manifest](../data/manifests/dataset.csv) ·
[Official split](../data/splits/official_seed42.csv) ·
[Split approval](../data/splits/official_seed42.json) ·
[Provenance](../README.md#official-dataset-and-provenance)

| Partition | Human | Inpainting | Text-to-image | Total | Source groups |
|---|---:|---:|---:|---:|---:|
| Train | 400 | 200 | 200 | 800 | 762 |
| Validation | 100 | 50 | 50 | 200 | 196 |

All 800 originals contribute to fitting, including 299 human JPEGs and 501 PNGs.
The validation set contains 74 human JPEGs and 126 PNGs. Of the PNGs, 26 are
human and 100 are AI.

## Implemented methods

**Image preprocessing.** Both JPEG (`.jpg` or `.jpeg`) and PNG are decoded
with Pillow and corrected for EXIF orientation. Images are resized with bicubic
interpolation while preserving aspect ratio, transparent pixels are composited
onto white, and the result is centered on a 224×224 RGB canvas with padding
color `(123, 117, 104)`. CLIP applies its pretrained image normalization before
encoding. The ResNet50 pipeline resizes the shorter edge to 232, center-crops
to 224×224, and uses ImageNet normalization. The full-image CLIP view preserves
the edges of the original composition.
[CLIP preprocessing](images.py) ·
[ResNet50 preprocessing](../legacy/artwork_classifier/extract_resnet.py)

All JPEG re-encoding happens in memory. The canonical view applies the same
JPEG Q90 round trip to both original formats. Existing JPEG artifacts can
persist after conversion to PNG because PNG stores the already altered pixels
losslessly. Re-encoding a PNG as JPEG adds lossy compression and can preserve
earlier artifacts. The shared Q90 step standardizes the final encoding, while
different compression histories can still leave different pixel patterns.

| View | Processing | Use |
|---|---|---|
| `canonical` | Full image, JPEG Q90, 4:4:4 | Training, official validation, single-image prediction |
| `jpeg70` | Full image, JPEG Q70, 4:4:4 | Training and paired stress testing |
| `center_crop` | Center 80% of the original width and height, then JPEG Q90, 4:4:4 | Training and paired stress testing |
| `jpeg_history` | Cap the long edge at 448 pixels, apply JPEG Q70 with 4:2:0, then apply the canonical pipeline | Training and paired stress testing |
| `lossless` | Keep the padded RGB pixels and skip the extra JPEG round trip | Paired stress testing |

**Frozen features and classifier.** The CLIP image encoder runs in evaluation
mode and returns L2-normalized 512-dimensional embeddings. The head is L2-regularized
logistic regression with the `lbfgs` solver, fixed `C=1`, and an AI score
threshold of `0.5`. The head receives only the embeddings. The original file
format is used in the evaluation audit.
[OpenAI CLIP](https://github.com/openai/CLIP)

**Training weights.** The final run stratifies by original width divided by
height. Portrait images are below 0.9, near-square images are between 0.9 and
1.1 inclusive, and landscape images are above 1.1. Within each stratum, the
total weight ratio is 50% human, 25% inpainting, and 25% text-to-image. The
weight of each stratum is proportional to the smallest share of any category's
images in that stratum. Each image's weight is split equally across its four
training views, for 3,200 embeddings. All 800 images receive positive weight,
with a weight-based effective sample size of 717.50.

## Completed experiments

The final results are saved in `outputs/clip_baseline_full/`. This run used
all 800 training images, four training views, and aspect-ratio weighting. It
ran on CPU. The earlier run in `outputs/clip_baseline/` fitted the head on 501
original PNGs with three training views. The two runs differ in training
membership, weighting, and view configuration, so their score difference
cannot isolate the effect of any one change. The final head was fitted on the
official training partition with fixed settings and evaluated on official
validation. No cross-validation or threshold search was run.

## Official validation results

All rows use the same 200 validation images. AI is the positive class and
AUROC uses each model's continuous scores. The final CLIP results use the full
image Q90 view and the fixed `0.5` threshold.

| Method | Original training images | Accuracy / balanced accuracy | AI precision | AI recall | AI F1 | AUROC | Human FPR | Original JPEG false positives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen ResNet50 + RBF SVM | 800 | 71.00% | 80.00% | 56.00% | 65.88% | 0.7860 | 14.00% | 11/74 (14.86%) |
| Earlier CLIP + logistic regression | 501 | 71.50% | 73.63% | 67.00% | 70.16% | 0.8073 | 24.00% | 20/74 (27.03%) |
| **Final CLIP + logistic regression** | **800** | **75.50%** | **82.28%** | **65.00%** | **72.63%** | **0.8150** | **14.00%** | **10/74 (13.51%)** |

The final CLIP confusion matrix uses true rows and predicted columns, both
ordered `[Human, AI]`.

```text
[[86, 14],
 [35, 65]]
```

| Method | Inpainting recall (50 images) | Text-to-image recall (50 images) |
|---|---:|---:|
| Frozen ResNet50 + RBF SVM | 28% | 84% |
| Earlier CLIP + logistic regression | 40% | 94% |
| Final CLIP + logistic regression | 38% | 92% |

The final CLIP run achieved 4.50 percentage points higher balanced accuracy
than ResNet50 and correctly classified 65 AI images versus 56. Both models
flagged 14 human images as AI. The final CLIP run missed 31 inpainting and
4 text-to-image examples.
[Saved ResNet50 metrics](../results/selected_rbf_validation_seed42/resnet_rbf/model.metrics.json)

### Original format and aspect-ratio breakdown

| Validation subset | Images | Balanced accuracy | AUROC | Human FPR |
|---|---:|---:|---:|---:|
| Original PNG | 126 | 74.81% | 0.8092 | 4/26 (15.38%) |
| Original JPEG | 74 | — | — | 10/74 (13.51%) |
| Landscape | 40 | 73.08% | 0.8022 | 3.85% |
| Portrait | 116 | 66.35% | 0.7243 | 16.39% |
| Near-square | 44 | 88.46% | 0.9901 | 23.08% |

All 74 original JPEGs are human, so that subset supports a human false-positive
rate only among the metrics shown. A format-only rule that labels JPEG as human
and PNG as AI reaches 87.00% balanced accuracy on full validation, illustrating
how strongly original file format correlates with the label in this dataset.

### Paired stress tests

The same fitted classifier scores the same 200 validation images under each
view. The flip rate is the fraction that crosses the `0.5` threshold relative
to the canonical full-image Q90 view.

| Validation view | Balanced accuracy | AUROC | Human FPR | Flip rate | Mean absolute AI score change |
|---|---:|---:|---:|---:|---:|
| Full-image JPEG Q70 | 72.50% | 0.8014 | 24.00% | 8.00% | 0.0397 |
| Center crop, JPEG Q90 | 76.50% | 0.7993 | 15.00% | 9.00% | 0.0426 |
| No extra JPEG re-encoding | 75.50% | 0.8145 | 7.00% | 7.00% | 0.0437 |
| Simulated earlier JPEG compression | 75.00% | 0.8082 | 21.00% | 6.50% | 0.0306 |

The text-to-image example received the higher canonical score in all four
validation pairs that shared a source ID with a human image. The validation
set contains zero same-source human/inpainting pairs.

### Data integrity and leakage audits

The runner verifies split approval and the manifest and split hashes, then
checks training image hashes and fits the head. After fitting, it checks
validation image hashes and extracts validation embeddings. Metrics for all
five validation views, subtype recalls, group breakdowns, and flip rates
were recomputed from the 200 saved prediction rows.

## Saved project structure

```text
clip_baseline/
    __main__.py                 # audit, train, and predict commands
    images.py                   # Image views and frozen CLIP encoder
    audit.py                    # Training weights, metrics, and stress tests
    requirements.txt           # Runtime dependencies and pinned CLIP revision
    tests/                     # Metadata, preprocessing, and synthetic CLI tests
outputs/clip_baseline_full/     # Final local run artifacts (Git-ignored)
    metrics.json               # Data audit, run metadata, and validation metrics
    predictions.csv            # Scores and labels for 200 images across five views
    model.json                 # Image configuration, 512 coefficients, intercept, threshold
```

## Setup

Install Python 3.11+ and Git. Run the PowerShell commands from the repository
root. The recorded run used NumPy 2.4.4, Pillow 12.2.0, scikit-learn 1.8.0,
PyTorch 2.14.1, and torchvision 0.29.2.

```powershell
python -m pip install -r clip_baseline/requirements.txt
```

For training, place the team's originals at the relative paths in the
manifest under `data/raw/filtered_pool/filtered_pool/{real,inpainting,text2image}`.
Use `--root` to point to another directory containing `data/raw`. The first
embedding extraction downloads the checkpoint to `data/cache/clip` and CLIP
checks its checksum. Device selection is automatic by default. Use
`--device cpu` or `--device cuda` to set it explicitly.
[Image manifest](../data/manifests/dataset.csv)

## Tests and read-only verification

```powershell
python -m unittest discover -s clip_baseline/tests -v
python -m clip_baseline audit
```

The audit reads the manifest and official split and reports format and aspect
distributions, training weight statistics, and the format-only reference.
The CLI test uses synthetic images and a substitute encoder. Both commands
run without the original images or pretrained weights.

## Reproduction commands

Use a fresh output path to reproduce the final CPU run. The training command
refuses an existing output directory.

```powershell
python -m clip_baseline train --device cpu --output outputs/reproduction/clip_baseline_full
python -m clip_baseline predict --model outputs/reproduction/clip_baseline_full/model.json --image data/raw/filtered_pool/filtered_pool/real/0001_0001_26.jpg
```

The prediction command returns the class label, class name, and logistic AI
score. To use the existing run, point `--model` at
`outputs/clip_baseline_full/model.json`. Prediction accepts JPEG, PNG, WebP, and
AVIF images and uses the same frozen CLIP checkpoint.

### Optional composition annotations

To use manual composition strata in a separate run, provide a CSV keyed by
manifest `sample_id` for all 800 training images. Validation annotations are
optional and enable subgroup metrics. If a stratum lacks a category, the
weighting retains a category-balanced portion so all images still contribute.
The final reported run used aspect-ratio strata.

```csv
sample_id,framing,background
example_sample_id,close_up,plain
```

Allowed framing values are `close_up`, `upper_body`, `full_body`, and
`other`. Allowed backgrounds are `plain`, `detailed`, and `unclear`.

```powershell
python -m clip_baseline train --content-labels path/to/content.csv --output outputs/clip_content_balance
```

## Limitations

The team has reused the official AniPrO validation set across experiments.
The [separate five-model test](../README.md#independent-test-results) reports
results on 200 team-collected images. Statistical significance and artist-level
independence remain unverified. AniPrO has no original AI JPEGs, so the paired
validation stress tests measure sensitivity to added compression on those images.
Aspect ratio is a proxy for composition. Style, subjects, backgrounds,
transparency, and compression history can still affect scores. Inpainting
has the lowest recall of the two AI subtypes.

## Last-block fine-tuning: first paired experiment

A separate PyTorch training entry point supports fine-tuning the final visual
Transformer block and a logistic regression head, with a matched frozen encoder
control. Both modes completed a five-epoch run on an RTX 3060
Laptop GPU. Fine-tuning increased validation accuracy from 75.5% to 76.5% and
AUROC from 0.7960 to 0.8347, correcting 15 errors while introducing 13 new ones.
Robustness effects were mixed; no independent-test superiority is established.
See the [English experiment report](../results/clip_last_block_seed42/README.md).
See [FINETUNE.md](FINETUNE.md) for offline checks, transfer/setup instructions,
training commands, checkpoint requirements and the exact frozen parameter scope.

## SVM head on fine-tuned CLIP

Start with the final `last.pt` from a `last-block` run on the official seed-42
split. The SVM runner restores the fine-tuned block into ViT-B/32, freezes the
encoder, and extracts the same L2-normalized embeddings from all four training
views. It fits a linear SVC with fixed `C=1`. Each original's training weight
is divided across its four views. Official validation uses the canonical Q90
view, with the four alternate views scored for the paired stress tests. AI is
predicted at a signed SVM margin of zero or above. AUROC uses the raw margins.

### Official validation results

The checkpoint from the team's RTX 3060 run was unavailable in this checkout.
This run reproduced the last-block fine-tuning on CPU with seed 42, five epochs,
batch size 8, and the recorded AdamW settings. Both heads below use the same
reproduced final-epoch encoder and the same 200 canonical validation images.

The PyTorch logistic regression head uses one linear logit, binary cross-entropy
with logits during training, and a sigmoid at inference. It was trained jointly
with the final visual block. The earlier scikit-learn logistic regression
baseline fitted its head on embeddings from a fully frozen CLIP encoder.

| Head | Accuracy / balanced accuracy | AUROC | AI precision | AI recall | AI F1 | Human FPR | Inpainting recall | Text-to-image recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch logistic regression (BCE) | 77.00% | 0.8353 | 85.53% | 65.00% | 73.86% | 11.00% | 40.00% | 90.00% |
| Linear SVM | 76.00% | 0.8196 | 79.55% | 70.00% | 74.47% | 18.00% | 48.00% | 92.00% |

The SVM detected five more AI images and flagged seven more human images as AI.
The SVM confusion matrix was `[[82, 18], [30, 70]]`, with true rows and
predicted columns in `[Human, AI]` order. The head fit used 3,200 training
embeddings and took 0.06 s after 112.64 s of CPU feature extraction. The five
validation views took 44.83 s to extract, score, and summarize. All five sets of
metrics were recomputed from the saved predictions.

### Reproduce last-block fine-tuning and SVM

Use a fresh output path. To reproduce both stages on CPU, run the commands
below from the repository root. If you have a completed last-block checkpoint
from the official split, pass its `last.pt` to the SVM commands.

```powershell
python -m clip_baseline.finetune train --mode last-block --device cpu --seed 42 --epochs 5 --batch-size 8 --workers 0 --output outputs/reproduction/clip_last_block_svm_encoder_seed42
python -m clip_baseline.svm train --device cpu --batch-size 8 --checkpoint outputs/reproduction/clip_last_block_svm_encoder_seed42/last.pt --output outputs/reproduction/clip_last_block_svm_seed42
python -m clip_baseline.svm predict --device cpu --checkpoint outputs/reproduction/clip_last_block_svm_encoder_seed42/last.pt --model outputs/reproduction/clip_last_block_svm_seed42/model.joblib --image path/to/image.png
```

The completed local run stores the checkpoint at
`outputs/clip_last_block_svm_encoder_seed42/last.pt` and the SVM artifacts in
`outputs/clip_last_block_svm_seed42/`. That directory contains the fitted
`model.joblib`, `metrics.json`, and `predictions.csv` with signed margins and
predicted labels for the five validation views. The model records the checkpoint
hash and checks it at prediction time. Load only trusted joblib files.

## Independent test results

This historical table uses the earlier three-folder test collection.

All three CLIP models scored the same 200 team-collected images. The test set
contains 100 human images, 87 images from the `AI/` folder, and 13 inpainting
images. The table reports the canonical JPEG Q90 view at the saved decision
thresholds. The two last-block heads use the same reproduced CLIP encoder.

| Model | Accuracy / balanced accuracy | AUROC | AI recall | Human FPR | Inpainting recall |
|---|---:|---:|---:|---:|---:|
| Frozen CLIP + logistic regression | **72.50%** | **0.7646** | **75.00%** | 30.00% | 9/13 (69.23%) |
| Last-block CLIP + logistic regression | 72.00% | 0.7566 | 71.00% | **27.00%** | 10/13 (76.92%) |
| Last-block CLIP + linear SVM | 70.00% | 0.7612 | 73.00% | 33.00% | 10/13 (76.92%) |

The frozen model classified 145 images correctly and the last-block logistic
model classified 144. With the same last-block encoder, the SVM detected two
additional AI images and flagged six additional human images as AI compared
with the logistic head.

The [project comparison](../README.md#independent-test-results) includes the
two aligned SVM baselines and artifact locations. The
[shared test workflow](../test_workflow/README.md#compare-the-five-models)
provides the comparison command.
