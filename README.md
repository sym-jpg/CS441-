# AI Artwork Classifier: PCA + SVM baseline

Lightweight CPU baseline. Human = 0; inpainting and text2image = AI = 1.
Original images stay in `data/raw/filtered_pool/filtered_pool/{real,inpainting,text2image}`.
No PyTorch or CUDA dependencies.

## Setup (PowerShell, from repository root)

```powershell
C:/Python312/python.exe -m venv .venv
.venv/Scripts/python.exe -m pip install --no-cache-dir -r requirements.txt
```

The Python installation path is machine-specific. `requirements-lock.txt` records the
tested environment; use it instead of requirements.txt to reproduce exact versions.

## Manifest and provisional split

```powershell
.venv/Scripts/python.exe -m artwork_classifier prepare
```

This reads images without changing them and writes `data/manifests/dataset.csv`,
`data/splits/provisional_seed42.csv`, and its JSON metadata. Paths are repository-relative;
sample IDs are stable path hashes; SHA-256 verifies file contents. `filename_id` preserves
the filename after the two leading indices: it is a provenance clue, NOT a verified
source artwork ID. Generator names are inferred from
filenames, not verified metadata. Prepare regenerates these files, so preserve an
agreed split and do not regenerate it independently for each model. The existing
`data/manifests/provenance.csv` is loaded automatically by `prepare`; explicit
`--provenance` can select another provenance file.

Without source links the split is exactly 80/20, seed 42, stratified by original
category. Duplicate hashes and known source/group links stay together. With groups,
the first seeded StratifiedGroupKFold fold gives an approximately 80/20 split;
group integrity takes priority over exact class counts.

Optional provenance CSV columns: `path,source_id,group_id`. Paths must match manifest
paths. IDs must be globally namespaced; derivatives and their originals should share
a source_id or group_id. Links are merged transitively, including exact hashes.

```powershell
.venv/Scripts/python.exe -m artwork_classifier prepare --provenance data/manifests/provenance.csv
```

All generated splits remain **provisional**. Unknown relationships cannot be protected
automatically. Obtain parent artwork/artist/source information from the dataset provider.
The team should review group overlap and category/generator counts, then publish one
official manifest and split for both CLIP and PCA/SVM. Its adjacent JSON must record
`status: "official"`, `provenance_confirmed: true`, and matching `manifest_sha256` and
`split_sha256` values. Do not change those flags until the team confirms provenance.

### Verified AniPro filename provenance

All 1,000 local filenames uniquely match the official AniPro file lists after removing
exactly two leading four-digit local indices. Original source IDs come from
`real/<ID>.<ext>` or the AI sample's parent directory `<category>/<ID>/<basename>`;
the AI filenames' embedded IDs agree with those parent directories. Prefix numbers
and generation markers such as `0000` and `0010` are not source IDs.
The manifest's `source_id` and `group_id` use `anipro:<ID>`.

Evidence is pinned to Hugging Face revision
`6741e22575b54f951881161506c48cb3665135d5` in `data/provenance/anipro/`:
the dataset card, all 15 small file lists, their SHA-256 hashes, and `verification.json`.
`data/manifests/provenance.csv` records each exact official path/file-list match.
These are filename/provenance checks, not remote image-content checksum verification.

There are 958 source groups: 916 singletons and 42 real/text2image pairs. No local
inpainting IDs overlap the other categories. The prior ungrouped split separated
10 source groups. The regenerated seed-42 group-aware split has zero source overlap,
with 400/200/200 training and 100/50/50 validation images (real/inpainting/text2image).
It remains provisional pending team approval; full training remains blocked.
Sample-level IDs, labels, image paths, and original image hashes are unchanged.
Existing smoke artifacts refer to the older split and should not be used for comparison.

Recheck mappings offline (no training or downloads):

```powershell
.venv/Scripts/python.exe -m artwork_classifier.provenance
.venv/Scripts/python.exe -m unittest discover -s tests -p test_provenance.py -v
```

To regenerate the verified manifest/provenance and grouped provisional split, append
`--apply` to the provenance command. Every original image hash and mapping is checked
before these files are updated. Shared sample IDs are documented by the
[AniPro dataset card](https://huggingface.co/datasets/YAN-LIU05/AniPro).
This does not establish independence by artist or other unknown source relationships.

## Tests and smoke test

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m artwork_classifier smoke
.venv/Scripts/python.exe -m artwork_classifier predict --model outputs/smoke/model.joblib --image data/raw/filtered_pool/filtered_pool/real/0001_0001_26.jpg
```

Smoke uses only 8 training and 4 validation images per category and 5 PCA components.
It is a functionality check, not a performance estimate. Artifacts go to ignored
`outputs/smoke/`. Images are verified against manifest hashes before training/evaluation.

## Full training (only after official split approval)

```powershell
.venv/Scripts/python.exe -m artwork_classifier train --split data/splits/official_seed42.csv
.venv/Scripts/python.exe -m artwork_classifier train --split data/splits/official_seed42.csv --components 100 --kernel rbf --c 1 --gamma scale --model outputs/rbf.joblib
```

Defaults: 100 randomized PCA components, seed 42, linear SVM, C=1. PCA fits on training
features only. Preprocessing applies EXIF orientation, composites transparency on white,
converts to RGB, stretches to 64×64 with Lanczos, divides float32 pixels by 255, and
flattens. The stretch policy is deliberate and may distort aspect ratios.

Saved bundles contain the fitted pipeline and configuration/checksums. Only load trusted
joblib files. Decision scores are signed SVM margins (positive favors AI), not probabilities.
Metrics JSON reports accuracy, AI-positive precision/recall/F1, human false-positive rate,
ROC-AUC, and a confusion matrix (true rows/predicted columns, Human then AI).
Subtype performance is AI detection recall separately for inpainting and text2image;
subtype-only ROC-AUC/precision are not meaningful without negative examples.
Predictions CSV contains sample IDs, true labels, predictions, and decision scores.

Do any hyperparameter search inside the training partition, refitting PCA within each
fold and respecting source groups. Do not tune repeatedly on shared validation results.
CLIP should consume identical sample IDs/split membership with its own preprocessing.

Known dataset limitations: PNG/JPEG composition and source resolution correlate with
labels; common preprocessing does not remove compression/source artifacts. No sampling,
image copying, or changes to original images are performed by this project.
