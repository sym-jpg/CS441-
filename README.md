# AI Artwork Classifier

The classifier assigns label 0 to human artwork and label 1 to AI artwork.

## Final report results

The revised experiment uses 500 human and 500 text-to-image illustrations
with no inpainting in training or validation. All six models share the
[800/200 split](results/clip_replacement_seed42/split_seed42.csv) and the
same [200 independent test images](results/clip_replacement_seed42/test_verification.csv).
Use the `canonical` view (JPEG Q90) for the report comparison.

Only the validation accuracy column uses the validation set. The remaining
metrics use the current test set of 100 AI and 100 human images.

| Model | Validation accuracy | Test accuracy | AI precision | AI recall | AI F1 | Human FPR | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA100 + linear SVM | 66.0% | 49.5% | 49.5% | 47.0% | 48.2% | 48.0% | 0.5015 |
| PCA50 + RBF SVM | 66.5% | 53.0% | 53.1% | 51.0% | 52.0% | 45.0% | 0.5707 |
| ResNet50 + RBF SVM | 87.0% | 54.0% | 59.5% | 25.0% | 35.2% | 17.0% | 0.6371 |
| Frozen CLIP + logistic regression | 92.5% | 72.0% | 80.6% | 58.0% | 67.4% | 14.0% | 0.8162 |
| Last-block CLIP + logistic head | 97.5% | 72.0% | 92.3% | 48.0% | 63.2% | 4.0% | 0.8364 |
| Last-block CLIP + linear SVM | 97.5% | 72.0% | 92.3% | 48.0% | 63.2% | 4.0% | 0.8534 |

Fine-tuning improved validation accuracy by five percentage points. On the
independent test, each tuned model flagged 10 fewer human images and missed
10 more AI images than frozen CLIP. The two tuned heads made identical
binary decisions at their fixed thresholds, despite ranking images differently.

| Models | Code | Metrics | Per-image results |
| --- | --- | --- | --- |
| Pixel PCA with linear or RBF SVM, ResNet50 with RBF SVM | [Feature extraction and fitting](artwork_classifier_refactor_clip_aligned/train.py) | [Comparison](results/baselines_replacement_seed42/comparison.csv) | [Predictions](results/baselines_replacement_seed42/predictions.csv) |
| Frozen CLIP, last-block CLIP with logistic and SVM heads | [Training and evaluation](experiments/clip_replacement.py) | [Comparison](results/clip_replacement_seed42/comparison.csv) | [Predictions](results/clip_replacement_seed42/predictions.csv) |

See the [baseline run notes](results/baselines_replacement_seed42/README.md)
and [CLIP run notes](results/clip_replacement_seed42/README.md) for settings,
input files and checks. The [test workflow](test_workflow/README.md#evaluate-the-final-report-clip-models)
can reload the three local CLIP models from `outputs/`.
The original study below used inpainting and
an earlier version of the [independent test](#independent-test-results).

## Official dataset and provenance

The original filtered dataset contains 1,000 images: 500 real, 250 inpainting,
and 250 text2image. Original images were never modified or duplicated. The manifest
records relative paths, stable sample IDs, binary labels, original categories,
filename-inferred generators, SHA-256 hashes, dimensions, color modes, source IDs,
and leakage-group IDs. All images decoded successfully; no byte-identical or
identical decoded-image duplicates were found. No additional sampling was needed.

All 1,000 filenames/source IDs match official AniPrO file lists at revision
`6741e22575b54f951881161506c48cb3665135d5`. Remove exactly the two local four-digit
index prefixes to recover the original basename. Source IDs come from official
`real/<ID>.<ext>` or `<AI category>/<ID>/<basename>` paths; generation markers
`0000` and `0010` are not IDs. Namespaced `anipro:<ID>` source/group IDs link records.
There are 958 source groups: 916 singletons and 42 real/text2image pairs. Local
inpainting IDs do not overlap the other categories. Exact mapping evidence is in
`data/manifests/provenance.csv` and `data/provenance/anipro/`.

Additionally, 15 randomly sampled images (5 per category, seed 42) were compared
against their upstream archive entries at the pinned revision. All 15 matched in
SHA-256, dimensions, and decoded RGB pixels. Only selected encrypted archive entries
were retrieved using bounded HTTP ranges; no full archives were downloaded, and
temporary images/dependencies were removed. Reports with per-image paths and full
hashes are in `results/provenance_content_sample_seed42/`. **Full upstream content
identity is verified for those 15 samples, not all 1,000.** Local manifest hash
checks during training are not additional upstream content checks.

The team approved `data/splits/official_seed42.csv` on November 23, 2026. Its JSON
preserves provenance evidence and records approval. Membership is byte-identical
to the historical provisional seed 42 split:

- Train: 800 images (400 real, 200 inpainting, 200 text2image); 762 source groups.
- Validation: 200 images (100 real, 50 inpainting, 50 text2image); 196 source groups.
- Zero train/validation overlap in source IDs, leakage groups, image hashes, or sample IDs.

The earlier ungrouped split separated 10 linked pairs. The approved group-aware
split separates none. Keep the official CSV/JSON unchanged; `prepare` and
`provenance --apply` are recovery tools that generate provisional artifacts and
are not required for reproduction. Artist-level independence remains unverified.
Upstream data attribution/license is preserved in the dataset card; see
[AniPrO](https://huggingface.co/datasets/YAN-LIU05/AniPro).

## Implemented methods

**Pixel PCA/SVM:** EXIF orientation; composite alpha on white; RGB; stretch resize
to 64x64 with Lanczos; float32 /255; flatten to 12,288 features. PCA uses the randomized
solver, seed 42, and no whitening. No extra pixel StandardScaler is used. The original
baseline is PCA100 + linear SVC, C=1. The RBF model uses PCA50, C=1, gamma=0.001.

**Frozen ResNet50/SVM:** ImageNet `ResNet50_Weights.IMAGENET1K_V2`, final classification
layer replaced with Identity, 2048D global-average-pooled features. Official transforms
resize to 232, center-crop 224, use bilinear interpolation, and normalize with ImageNet
mean/std. EXIF, RGB and white alpha compositing are retained. All weights are frozen;
eval mode freezes BatchNorm statistics; inference mode disables gradients. A single
800x2048 float32 training array was extracted on an RTX3060 GPU and cached. SVMs use
fold-local StandardScaler, no PCA. The CV-selected RBF model uses C=1, gamma=scale.

**Evaluation/persistence:** AI-positive precision, recall and F1; accuracy, balanced
accuracy, ROC-AUC from SVM margins, human false-positive rate, confusion matrix, and
recall separately for inpainting/text2image. SVM margins are not probabilities.
`model.save_model`/`load_model` serialize fitted sklearn pipelines plus configuration,
versions and checksums via joblib. The ResNet bundle expects 2048D embeddings and
includes its scaler/SVM; it does not duplicate the Torch checkpoint. Pixel-only
`predict_image` must not be used with a ResNet bundle. Load trusted joblib files only.

## Completed cross-validation experiments

All CV uses only the same 800 training images. Five-fold StratifiedGroupKFold is
stratified by original category and grouped by source ID, seed 42. The exact archived
fold assignments are reused by sample ID. Each heldout fold has 160 images
(80 real, 40 inpainting, 40 text2image); each fit uses 640. Source/group/hash overlap
checks pass. Fresh PCA or StandardScaler is fitted inside every fold, never on
heldout features. Fitting is serial (`n_jobs=1`). Model selection uses mean CV balanced
accuracy, with deterministic grid-order ties favoring smaller C.

Completed grids:

- Pixel linear: PCA=[50,100,200], C=[0.1,1,10] (9 configurations, 45 fits).
- Pixel RBF: PCA50, C=[0.1,1,10], gamma=[scale,0.001,0.01] (9 configurations).
- ResNet linear: no PCA, C=[0.1,1,10] (3 configurations).
- ResNet RBF: no PCA, C=[0.1,1,10], gamma=[scale,0.001,0.01] (9 configurations).
- Original baseline settings were also re-evaluated on the same folds as a reference.

Selected CV representatives (percentages except AUROC; balanced accuracy shows
population SD over five folds). Accuracy equals balanced accuracy in these balanced folds:

| Representation / SVM | Selected settings | Accuracy / balanced accuracy +/- SD | AI F1 | AUROC | Human FPR | Grid CV time |
|---|---|---:|---:|---:|---:|---:|
| Original pixels, PCA100 linear | C=1 | 51.375 +/- 2.995 | 49.04 | 0.5315 | 44.25 | 19.72s (1 config) |
| Pixel linear search, PCA50 | C=0.1 | 55.375 +/- 4.377 | 52.87 | not retained | not retained | 538.98s (9 configs) |
| Pixels, PCA50 RBF | C=1, gamma=0.001 | 56.750 +/- 1.829 | 55.69 | 0.6038 | 41.25 | 89.52s (9 configs) |
| ResNet50 linear | C=0.1 | 63.375 +/- 2.222 | 63.44 | 0.6876 | 36.75 | 3.16s (3 configs) |
| ResNet50 RBF | C=1, gamma=scale | 64.375 +/- 3.036 | 62.39 | 0.6899 | 30.50 | 14.33s (9 configs) |

Grid times exclude shared feature preparation. RBF ResNet C=1 and C=10 with gamma=scale
tie at 64.375%; C=1 was selected. All three linear ResNet C values tie; C=0.1 was selected.
These are selection CV scores, not unbiased final-test estimates. Complete nine-row
linear CV scores and folds remain in `results/experiment_archive/linear_cv_seed42/`;
the later 22-configuration comparison and 110 fold records are in
`results/rbf_resnet_cv_seed42/`. The historical linear grid did not retain CV AUROC/FPR;
no values were invented or recomputed during handoff.

## Official validation results

Each completed model below was fitted on all 800 training images and evaluated once
for that experiment on all 200 official validation images. The two RBF configurations
were fixed before their validation evaluation; no additional tuning or threshold search
was performed. AI=1 is positive; confusion matrices use true rows / predicted columns,
ordered [Human, AI].

| Method | Accuracy / balanced accuracy | Precision | Recall | F1 | ROC-AUC | Human FPR |
|---|---:|---:|---:|---:|---:|---:|
| Original PCA100 + linear, C=1 | **48.50%** | 48.48% | 48.00% | 48.24% | 0.4895 | 51.00% |
| Historical PCA50 + linear, C=0.1 | 51.00% | 51.14% | 45.00% | 47.87% | 0.5159 | 43.00% |
| PCA50 + RBF, C=1, gamma=0.001 | **58.00%** | 58.51% | 55.00% | 56.70% | 0.6442 | 39.00% |
| Frozen ResNet50 + RBF, C=1, gamma=scale | **71.00%** | 80.00% | 56.00% | 65.88% | 0.7860 | 14.00% |

```text
Original PCA100/linear:    [[49, 51], [52, 48]]
Historical PCA50/linear:   [[57, 43], [55, 45]]
Pixel PCA50/RBF:           [[61, 39], [45, 55]]
Frozen ResNet50/RBF:       [[86, 14], [44, 56]]
```

Subtype recall (50 validation images each):

| Method | Inpainting | Text-to-image |
|---|---:|---:|
| Original PCA100/linear | 36% | 60% |
| Historical PCA50/linear | 30% | 60% |
| Pixel PCA50/RBF | 38% | 72% |
| Frozen ResNet50/RBF | 28% | 84% |

The RBF models improve validation accuracy by 9.5 and 22.5 percentage points over
the original baseline. ResNet50 mainly improves human specificity and text-to-image
detection; inpainting recall remains weak at 28%, below the original baseline.
The 51% historical linear run's detailed predictions/model were removed during the
requested experiment cleanup; its recorded metrics are explicitly marked historical
in the lightweight archive and have not been retrained or reconstructed per image.

### Runtime and leakage audits

- Original baseline: 64.43s total; 2.31s fit.
- Historical nine-configuration linear experiment: 601.76s total, including 538.98s CV.
- Pixel/RBF + ResNet CV comparison: 238.30s total. Pixel preprocessing 47.25s;
  one frozen GPU extraction 51.76s. Per-candidate and per-fold runtimes are retained.
- Final two-model RBF evaluation: 119.36s total. Pixel fit 0.347s, scoring 20.977s;
  ResNet fit 0.287s, scoring 0.843s. Pixel train/validation preprocessing 42.23s/22.98s;
  validation embedding extraction process 24.71s. Training embeddings were reused.

Timings are observed wall times, not stable hardware benchmarks. The known
110-million-pixel training image raised a nonfatal Pillow warning; all images decoded.

Image hashes are verified against the local manifest. CV transformers match the means
of their 640 fit samples; final PCA/scaler fits use exactly 800 training samples. Both
RBF models were refitted before validation images were loaded. Learned transform
parameters remain unchanged during heldout scoring. Frozen/eval-mode ResNet weights,
transforms, versions, cache row order and hashes are checked. Validation prediction
CSVs contain exactly the approved 200 IDs. Saved metrics were independently recomputed
from predictions without additional model inference. Preservation hashes confirm the
baseline, shared metadata, training cache and original checkpoint stayed unchanged.

## Saved project structure

```text
artwork_classifier/
    dataset.py, provenance.py       # Manifest/source-ID/split checks
    preprocessing.py, model.py      # Pixel features, pipelines, save/load/predict
    evaluation.py, report.py        # Metrics and read-only result verification
    __main__.py                    # Baseline prepare/train/smoke/predict CLI
    tune_linear.py                 # Completed nine-configuration linear search
    compare_features.py             # Completed training-only pixel/ResNet CV comparison
    extract_resnet.py               # Standalone frozen GPU/CPU embedding extractor
    refit_selected_rbf.py           # Fixed two-model refit/validation workflow
data/
    raw/                           # Original images; ignored
    manifests/, splits/             # Tracked mapping and approved split metadata
    provenance/anipro/              # Tracked official card/lists/evidence
    cache/                         # Single weight/feature caches; ignored
results/
    baseline_linear_seed42/         # Original results and 200 validation predictions
    experiment_archive/linear_cv_seed42/ # Preserved folds, CV table, historical summary
    provenance_content_sample_seed42/   # 15-image content comparison table/hashes
    rbf_resnet_cv_seed42/            # All grids/fold scores, selected training OOF predictions
    selected_rbf_validation_seed42/ # Two final evaluations/configs/audits/predictions
outputs/                           # Local models and generated reproduction outputs; ignored
tests/                             # Synthetic unit tests and saved-result verification
requirements.txt, requirements-lock.txt # Lightweight sklearn environment
requirements-resnet.txt             # Optional separate frozen-extractor environment
```

All lightweight records, original console logs, configurations, selection records,
predictions and audits are retained. Raw images, Torch weights, numpy feature caches,
virtual environments and large models are excluded by `.gitignore`. The earlier
preliminary directories were deleted after preserving folds/CV summaries, recovering
about 2.73 MiB net by logical file size. Only one 800x2048 float32 ResNet cache (~6.25 MiB)
and one 200x2048 validation cache (~1.56 MiB) are retained locally, plus one 97.8 MiB
pretrained checkpoint. No fold-model checkpoints or duplicate Torch installations.
Historical audit hashes may name excluded local model files and earlier source/docs
versions; they record the completed run rather than a promise that documentation
never changes.

## Aligned legacy training

[`artwork_classifier_refactor_clip_aligned`](artwork_classifier_refactor_clip_aligned/README.md)
trains the old pixel/ResNet families with CLIP's canonical preprocessing.
The [aligned validation report](artwork_classifier_refactor_clip_aligned/RESULTS.md)
records results on the official AniPrO split.

## CLIP training and official validation

All three CLIP methods used the full 800-image AniPrO training partition and
the same 200-image official validation partition. The table reports the
canonical JPEG Q90 validation view. The last-block logistic and SVM heads
share the CLIP encoder from the five-epoch CPU reproduction.

| Model | Accuracy / balanced accuracy | AUROC | AI recall | Human FPR | Inpainting recall | Text-to-image recall |
|---|---:|---:|---:|---:|---:|---:|
| Frozen CLIP + logistic regression | 75.50% | 0.8150 | 65.00% | 14.00% | 38.00% | 92.00% |
| Last-block CLIP + logistic regression | **77.00%** | **0.8353** | 65.00% | **11.00%** | 40.00% | 90.00% |
| Last-block CLIP + linear SVM | 76.00% | 0.8196 | **70.00%** | 18.00% | **48.00%** | 92.00% |

In the CPU reproduction, weighted training binary cross-entropy fell from
0.5737 in epoch 1 to 0.0646 in epoch 5. The linear SVM was then fitted to
3,200 embeddings from four views of the 800 training images. The
[CLIP README](clip_baseline/README.md#svm-head-on-fine-tuned-clip) describes the
saved runs and reproduction commands.

The earlier RTX 3060 experiment used the same PyTorch head and training
settings in both runs. Official validation accuracy went from 75.50% with the
frozen encoder to 76.50% with last-block fine-tuning. Fine-tuning corrected
15 errors and introduced 13 new ones. See the
[paired experiment report](results/clip_last_block_seed42/README.md).

## Independent test results

**Historical five-model comparison.** This run used an earlier test collection.
For the revised training split and the current test collection, see
[Final report results](#final-report-results).

The team collected 200 images for a separate test set under
`data/raw/independent_test/`. The folder determines the binary label. The
`real/` folder contains 100 human images (label 0). The `AI/` and
`inpainting/` folders contain 87 and 13 images, respectively (label 1).
SHA-256 checks found zero byte-identical matches with the original AniPrO
dataset and zero byte-identical duplicates within the test set.

The five models were evaluated on CPU using their existing classifiers and
thresholds. The two last-block CLIP heads use the same reproduced encoder.
The aligned Pixel and ResNet SVMs were refitted on the original 800 AniPrO
training images before testing. All models scored the same images under five
preprocessing views. The table reports the canonical full-image JPEG Q90
view. Accuracy equals balanced accuracy because the binary classes each have
100 images.

| Model | Accuracy / balanced accuracy | AI precision | AI recall | AI F1 | AUROC | Human FPR | Inpainting recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen CLIP + logistic regression | **72.50%** | 71.43% | **75.00%** | **73.17%** | **0.7646** | 30.00% | 9/13 (69.23%) |
| Last-block CLIP + logistic regression | 72.00% | **72.45%** | 71.00% | 71.72% | 0.7566 | **27.00%** | **10/13 (76.92%)** |
| Last-block CLIP + linear SVM | 70.00% | 68.87% | 73.00% | 70.87% | 0.7612 | 33.00% | **10/13 (76.92%)** |
| CLIP-aligned Pixel PCA50 + RBF SVM | 56.50% | 57.14% | 52.00% | 54.45% | 0.5698 | 39.00% | 3/13 (23.08%) |
| CLIP-aligned ResNet50 + RBF SVM | 53.50% | 55.22% | 37.00% | 44.31% | 0.6007 | 30.00% | 2/13 (15.38%) |

Frozen CLIP and last-block CLIP with logistic regression classified 145 and
144 images correctly, respectively. The last-block logistic model flagged 27
human images as AI, compared with 30 for the frozen baseline, and detected one
more inpainting example. With the same fine-tuned encoder, the SVM detected
two more AI images than the logistic head and flagged six additional human
images as AI. The inpainting subset contains 13 images, so each image accounts
for about 7.7 percentage points of its recall.

The local results are in `outputs/independent_test_five_models_200/` and
include `labels.csv`, `predictions.csv`, and `metrics.json`. The metrics
for all 25 model/view combinations were recomputed from 5,000 saved prediction
rows. Git ignores the raw test images and local outputs. The
[test workflow](test_workflow/README.md#compare-the-five-models) documents the
folder layout and comparison command.

## Setup

PowerShell, from a fresh checkout:

```powershell
git clone --branch baseline/pca-svm https://github.com/sym-jpg/CS441-.git
cd CS441-
python -m venv .venv
.venv/Scripts/python.exe -m pip install --no-cache-dir -r requirements-lock.txt
.venv/Scripts/python.exe -m pip check
```

The measured sklearn environment used Python 3.12.10, NumPy 2.5.5, Pillow 12.3.0,
scikit-learn 1.9.1, SciPy 1.18.1 and joblib 1.6.0. Exact transitive pins are in the lock
file; requirements.txt supplies compatible ranges. Baseline/pixel code needs no Torch.
Installation paths are machine-specific; substitute the corresponding Python executable.
On Linux/macOS use python3.12 and .venv/bin/python instead of Windows paths.

Frozen extraction reused an existing Python 3.9.12 environment with torch 2.5.1+cu121,
torchvision 0.20.1+cu121, NumPy 1.21.5 and Pillow 11.3.0. The reproduction commands
use `$extractorPython` for a matching interpreter, configured below.

If a matching extractor environment is unavailable, an optional isolated setup is:

```powershell
py -3.9 -m venv .venv-resnet
.venv-resnet/Scripts/python.exe -m pip install --no-cache-dir -r requirements-resnet.txt --extra-index-url https://download.pytorch.org/whl/cu121
$extractorPython = (Resolve-Path .venv-resnet/Scripts/python.exe).Path
```

A Python 3.9 installation is required for those exact extractor pins. GPU extraction
is used when torch.cuda.is_available(); otherwise the extractor uses CPU. Reusing an
existing environment avoids installing another CUDA runtime. No installation or new
experiments were performed as part of this handoff.

For training/inference, obtain the team's existing filtered images privately at the
exact manifest paths under `data/raw/filtered_pool/filtered_pool/{real,inpainting,text2image}`.
Do not resample or regenerate the official split. The checks below work without images.

## Tests and read-only verification

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m artwork_classifier.report --results results/baseline_linear_seed42
.venv/Scripts/python.exe -m artwork_classifier.report --results results/selected_rbf_validation_seed42/pixel_rbf
.venv/Scripts/python.exe -m artwork_classifier.report --results results/selected_rbf_validation_seed42/resnet_rbf
```

The report verifies split approval, hashes, source disjointness, exact prediction IDs
and labels, and recomputes saved validation metrics. Tests fit only tiny synthetic
fixtures; they do not retrain full models or access raw validation/test images.
With the images present, filename/source provenance can also be audited read-only:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.provenance
```

## Reproduction commands (documented, not executed during handoff)

Use fresh ignored `outputs/reproduction/` paths to preserve published records. Search
and refit runners refuse existing result/model targets. Numerical scores and timings
can vary across hardware/BLAS implementations; model hashes need not reproduce bitwise.

Original baseline and its built-in validation evaluation:

```powershell
.venv/Scripts/python.exe -m artwork_classifier train --manifest data/manifests/dataset.csv --split data/splits/official_seed42.csv --components 100 --kernel linear --c 1 --model outputs/reproduction/baseline/model.joblib
.venv/Scripts/python.exe -m artwork_classifier.report --results outputs/reproduction/baseline
```

Completed nine-configuration pixel/linear CV search and selected-model validation:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.tune_linear --output-dir outputs/reproduction/linear_grid --model outputs/reproduction/linear_grid/model.joblib
```

For ResNet workflows, first locate/reuse the single official checkpoint. Only if it
is missing, the following command retrieves it and verifies its full recorded hash:

```powershell
New-Item -ItemType Directory -Force data/cache/torch/hub/checkpoints | Out-Null
.venv/Scripts/python.exe -c "from pathlib import Path; import urllib.request,hashlib; p=Path('data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth'); p.exists() or urllib.request.urlretrieve('https://download.pytorch.org/models/resnet50-11ad3fa6.pth',p); assert hashlib.sha256(p.read_bytes()).hexdigest()=='11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'"
```

Reproduce the completed training-only pixel/RBF and ResNet/SVM CV comparison. This
creates/reuses one training embedding cache; validation/test images are not accessed:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.compare_features --extractor-python $extractorPython --output-dir outputs/reproduction/rbf_resnet_cv
```

Refit the two fixed CV-selected RBF configurations and evaluate each once on official
validation, reusing that training cache and the same checkpoint:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.refit_selected_rbf --extractor-python $extractorPython --cv-results outputs/reproduction/rbf_resnet_cv --output-dir outputs/reproduction/selected_validation --model-dir outputs/reproduction/selected_models
.venv/Scripts/python.exe -m artwork_classifier.report --results outputs/reproduction/selected_validation/pixel_rbf
.venv/Scripts/python.exe -m artwork_classifier.report --results outputs/reproduction/selected_validation/resnet_rbf
```

Pixel-model single-image prediction (after baseline reproduction):

```powershell
.venv/Scripts/python.exe -m artwork_classifier predict --model outputs/reproduction/baseline/model.joblib --image data/raw/filtered_pool/filtered_pool/real/0001_0001_26.jpg
```

ResNet inference requires the same frozen 2048D features followed by the saved
StandardScaler/SVM pipeline; it is not compatible with the pixel-only prediction helper.

## Baseline diagnostics

```powershell
.venv/Scripts/python.exe -m artwork_classifier.prediction_audit --results results/baseline_linear_seed42 --output-prefix reports/baseline_validation --bootstrap-replicates 2000
```

This writes validation errors and source-group bootstrap intervals. The validation
set has been reused and is not final-test evidence.

```powershell
.venv/Scripts/python.exe -m artwork_classifier.model_diagnostics --model outputs/reproduction/baseline/model.joblib --output-dir outputs/reproduction/baseline_model_diagnostics
```

The historical figures are under `legacy/reports/baseline_model_diagnostics/`.

## JPEG Compression Robustness and Format Bias Analysis

An independent experiment used 500 human and 500 text-to-image AniPrO images,
excluding inpainting, with a separate verified experimental split (seed 42):
800 training and 200 validation images, balanced by class and source-disjoint.
This is not the teammate's original split. Each model was trained separately
at JPEG Q90 and Q75, then evaluated on both qualities with otherwise identical
preprocessing, including 4:4:4 subsampling. The table shows matched-quality
balanced accuracy (BA).

| Model | Q90 BA | Q75 BA |
| --- | ---: | ---: |
| Pixel PCA100 + Linear SVM | 65.5% | 66.5% |
| Pixel PCA50 + RBF SVM | 66.5% | 67.0% |
| ResNet50 + RBF SVM | 87.0% | 88.5% |

A training-derived format-only baseline using actual original image formats
achieved 87.5% accuracy. The Q90-trained ResNet correctly classified 24 of 25
originally PNG human images (96%) at Q90. Q90-trained model prediction flip
rates under Q75 validation were 0%, 0%, and 4.5%, respectively. These findings
provide evidence against a simple format-only classification explanation,
but do not establish that format bias has been eliminated. These six Q90/Q75
fits were evaluated on validation only. The [final report](#final-report-results)
uses separate Q90 baseline fits on the same split for validation and testing.

See the [experiment settings and reproduction commands](experiments/JPEG_QUALITY.md),
[all twelve validation conditions](results/jpeg_quality_replacement_seed42_run1/README.md),
and [original-format subgroup diagnostics](results/jpeg_quality_format_diagnostics_seed42_run1/README.md)
for configurations, predictions, paired changes, runtime and limitations.

## Limitations

The official validation set has been reused across experiments, and selected CV
scores can be optimistic after search. The independent test results describe
one team-collected set of 200 images. Artist-level independence and statistical
significance remain unverified. In AniPrO, original file format correlates with
the label because all AI images are PNG while human images include JPEG and PNG.
Format, resolution, compression history, signatures, and watermarks may affect
predictions. Full upstream content identity beyond the 15 checked AniPrO samples
remains unverified.
