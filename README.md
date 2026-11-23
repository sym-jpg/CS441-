# AI Artwork Classifier — PCA + SVM Part A

CPU-only traditional ML baseline. Human = 0; AI = 1 combines `inpainting` and
`text2image`. No PyTorch or CUDA is required.

## Completed baseline experiment

The team approved `data/splits/official_seed42.csv` on November 23, 2026. Its JSON
preserves the original provenance evidence and records approval. Membership is
byte-identical to the provisional seed-42 split, which remains a historical record.
The completed baseline uses this frozen official split.

- Training: 800 images (400 Human, 200 inpainting, 200 text2image).
- Validation: 200 images (100 Human, 50 inpainting, 50 text2image).
- Source groups: 762 training, 196 validation; zero source-ID overlap.

The initial full run used 64×64 RGB pixels, 100 PCA components, and linear SVM C=1:

- Accuracy and balanced accuracy: **48.50%**.
- AI precision: **48.48%**; recall: **48.00%**; F1: **48.24%**.
- ROC-AUC: **0.4895**; human false-positive rate: **51.00%**.
- AI subtype recall: inpainting **36%**, text2image **60%** (50 samples each).
- Total wall time: **64.43 seconds**; model fitting: **2.31 seconds**.

Confusion matrix, true rows / predicted columns, order `[Human, AI]`:

```text
[[49, 51],
 [52, 48]]
```

This fixed baseline performed near chance. No hyperparameter tuning was performed.
Runtime depends on the machine. PCA explains approximately 80.49% of training variance.
One 110-million-pixel image triggered Pillow's size warning but decoded successfully.

Tracked initial results are in `results/baseline_linear_seed42/`:

- `model.metrics.json`: exact metrics, configuration, timings, and leakage checks.
- `model.predictions.csv`: all 200 validation sample IDs, paths, source IDs, labels,
  predictions, and signed decision scores.
- `model.config.json`, `model.runtime.json`, `model.verification.json`.
- `artifact_audit.json`: original run artifact hashes and independent verification.
- `training.log`: original console output and image-size warning.

These tracked files preserve the initial full run. The audit includes a
hash of `model.joblib`; that model is deliberately excluded from Git. Reproduce it
locally using the command below. Raw images, environments, caches, and generated
models stay outside the tracked repository. All results are validation results, not
estimates from a separate untouched test set.

## Project structure and implementation

```text
artwork_classifier/
    dataset.py          # Manifest creation, hashes, category labels, grouped splits
    provenance.py       # Official AniPrO filename/source-ID verification
    preprocessing.py    # RGB pixel feature preparation
    model.py            # PCA/SVM construction, joblib saving/loading, prediction
    evaluation.py       # Binary and AI-subtype evaluation metrics
    report.py           # Verify and recompute recorded validation results
    __main__.py         # prepare, train, smoke, and predict commands
data/
    raw/                # Original images; ignored by Git
    manifests/          # Dataset manifest and verified provenance mapping
    splits/             # Official split, approval metadata, provisional history
    provenance/anipro/  # Official file lists, dataset card, verification evidence
results/baseline_linear_seed42/  # Tracked initial results and predictions
outputs/                # Local models and generated artifacts; ignored by Git
tests/                  # 15 baseline, provenance, and result-verification tests
requirements.txt        # Compatible dependency ranges
requirements-lock.txt   # Exact tested dependency versions
```

The implementation uses NumPy, Pillow, scikit-learn, and joblib; the lock file also
records SciPy, threadpoolctl, narwhals, and cloudpickle dependencies. It is modular,
CPU-compatible, and reproducible through fixed seeds, shared membership, file hashes,
and saved configuration.

Dataset preparation enumerates the existing images without copying or modifying them.
The manifest records stable path-based sample IDs, repository-relative paths, binary
labels, original categories, filename-inferred generators, SHA-256 hashes, dimensions,
color modes, source IDs, and leakage-group IDs. The seed-42 split is approximately
80/20 by grouped stratification on the original three categories; for this dataset it
produced exactly 800/200 images. Source/group links and duplicate hashes stay together.
No further sampling was needed for the existing 500/250/250 filtered dataset.

`model.save_model` stores the fitted PCA/SVM pipeline with preprocessing settings,
versions, and manifest/split checksums. `model.load_model` restores that bundle, and
`model.predict_image` applies the same preprocessing before returning a binary label
and signed SVM decision score. Model files remain local and are excluded from Git.

## Setup

From a fresh checkout (PowerShell):

```powershell
git clone --branch baseline/pca-svm https://github.com/sym-jpg/CS441-.git
cd CS441-
C:/Python312/python.exe -m venv .venv
.venv/Scripts/python.exe -m pip install --no-cache-dir -r requirements-lock.txt
.venv/Scripts/python.exe -m pip check
```

`C:/Python312/python.exe` is the Python 3.12.10 installation used for Part A. On another
machine, substitute its Python 3.12 executable; subsequent commands are unchanged.
The exact tested dependencies are pinned in `requirements-lock.txt`.
`requirements.txt` supplies compatible version ranges for development instead.
For Linux/macOS, use `python3.12 -m venv .venv` and `.venv/bin/python` in place of the
Windows executable paths.

For training or inference, obtain the team's existing filtered dataset privately and
restore the exact paths in `data/manifests/dataset.csv`:

```text
data/raw/filtered_pool/filtered_pool/
    real/          # 500 images
    inpainting/    # 250 images
    text2image/    # 250 images
```

Do not resample, rename, or modify images. Manifest SHA-256 values detect changed
files. The original dataset is [AniPro](https://huggingface.co/datasets/YAN-LIU05/AniPro);
this repository does not download it automatically. Its data license and attribution
are preserved in `data/provenance/anipro/dataset-card.md`.

## Tests and evaluation without training

These commands work without raw images or a trained model:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m artwork_classifier.report --results results/baseline_linear_seed42
```

The report command checks official status, manifest/split hashes, zero source-ID
leakage, exact validation membership, and labels. It recomputes every metric from
the recorded predictions and rejects discrepancies with the saved report. This
validates the published results; it does not recreate image inference.
Unit tests fit only tiny synthetic fixtures, not a full dataset experiment.

## Reproduce full training and validation

Requires the original images and the approved split. Run from the repository root:

```powershell
.venv/Scripts/python.exe -m artwork_classifier train --manifest data/manifests/dataset.csv --split data/splits/official_seed42.csv --components 100 --kernel linear --c 1 --model outputs/reproduction_linear_seed42/model.joblib
.venv/Scripts/python.exe -m artwork_classifier.report --results outputs/reproduction_linear_seed42
```

`train` performs both fitting on all 800 training images and evaluation on all 200
validation images. Using a separate output directory preserves the initial run.
The report command then independently recomputes metrics from that run's predictions.
The results above come from the initial full run; reproduction commands are provided
without running additional experiments.

Single-image prediction after reproduction:

```powershell
.venv/Scripts/python.exe -m artwork_classifier predict --model outputs/reproduction_linear_seed42/model.joblib --image data/raw/filtered_pool/filtered_pool/real/0001_0001_26.jpg
```

Configuration: seed 42, EXIF orientation applied, alpha composited on white, RGB,
stretch resize to 64×64 with Lanczos, float32 division by 255, then flatten to 12,288
features. PCA uses the randomized solver, 100 components, no whitening. SVC uses
`kernel=linear`, C=1; gamma is irrelevant to the linear kernel. Positive SVM margins
favor AI and are not calibrated probabilities. Small numerical differences between
BLAS implementations and batch sizes are possible; runtime and binary model hashes
need not be identical across machines.

The run verifies every image hash, fits PCA only on training features, checks its
sample count and mean against those features, loads validation features after fitting,
and verifies that PCA parameters remain unchanged during evaluation. Metrics include
balanced accuracy and AI-positive precision/recall/F1. Confusion matrix order is
Human then AI. Subtype-only performance is recall; subtype-only ROC-AUC is undefined
without negative examples. Model loading uses joblib: load trusted files only.

## Provenance and split recovery

All 1,000 filenames match exactly one official AniPro filename after removing the
two local four-digit index prefixes. The source ID comes from `real/<ID>.<ext>` or
an AI image's official parent directory `<category>/<ID>/<basename>`, not the local
prefix or generation markers `0000`/`0010`. Manifest source/group IDs use `anipro:<ID>`.

Evidence is pinned to dataset revision `6741e22575b54f951881161506c48cb3665135d5`:
`data/provenance/anipro/` contains the dataset card, 15 small official filename lists,
and verification metadata. `data/manifests/provenance.csv` records each exact match.
There are 958 source IDs: 916 singletons and 42 Human/text2image pairs. No local
inpainting IDs overlap the other categories. The earlier ungrouped split separated
10 linked pairs; the approved group-aware split separates none.

With the images present, audit provenance without changing files:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.provenance
```

`prepare` and `provenance --apply` are recovery/development tools that regenerate
provisional metadata. They are not required for reproduction and must not replace the
approved official split. Source filename mapping is verified; remote image-content
identity and artist-level independence have not been established. Image format and
resolution correlate with labels, and preprocessing does not remove all source or
compression artifacts.
