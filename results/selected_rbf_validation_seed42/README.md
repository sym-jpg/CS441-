# Fixed CV-selected RBF models: official validation evaluation

Exactly two models were refitted on all 800 official training images and each was
evaluated once on the same official 200-image validation set. No new tuning, threshold
selection, independent test access, downloads, or changes to baseline artifacts occurred.

## Fixed configurations

- Pixel model: unchanged original EXIF orientation, white alpha compositing, RGB,
  64x64 Lanczos resize, float32 /255 and flattening; PCA50 randomized solver seed42;
  RBF SVM C=1, gamma=0.001. No additional scaler.
- ResNet model: cached 2048D float32 IMAGENET1K_V2 features from frozen ResNet50 with
  the classification layer removed. StandardScaler fit on all 800 training embeddings,
  no PCA, RBF SVM C=1, gamma=scale. The same checkpoint and official resize232 /
  center-crop224 / ImageNet normalization were used to extract validation features.
  Frozen/eval-mode extraction used the existing RTX3060 CUDA environment.

Both models were fitted before any validation images were loaded in this run. The
training embedding cache was reused without modification. Validation feature cache:
`data/cache/resnet50_validation/features.npy` (200x2048 float32, 1,638,528 bytes).
The existing checkpoint and 800-row training cache were preserved and hash-checked.

## Actual validation results

AI=1 is the positive class; Human=0. Validation contains 100 Human, 50 inpainting,
and 50 text2image images.

| Metric | Pixel PCA50 / RBF | Frozen ResNet50 / RBF |
|---|---:|---:|
| Accuracy | 58.00% | 71.00% |
| Balanced accuracy | 58.00% | 71.00% |
| AI precision | 58.51% | 80.00% |
| AI recall | 55.00% | 56.00% |
| AI F1 | 56.70% | 65.88% |
| ROC-AUC | 0.6442 | 0.7860 |
| Human false-positive rate | 39.00% | 14.00% |
| Inpainting recall (50 images) | 38.00% | 28.00% |
| Text2image recall (50 images) | 72.00% | 84.00% |

Confusion matrices have true rows / predicted columns, ordered [Human, AI]:

```text
Pixel PCA50/RBF: [[61, 39], [45, 55]]
ResNet50/RBF:    [[86, 14], [44, 56]]
```

The original PCA100/linear baseline remains unchanged: accuracy48.5%, F1 48.24%,
ROC-AUC0.4895, human FPR51%. Pixel RBF improves accuracy by 9.50 percentage points;
ResNet RBF improves it by 22.50 points. ResNet overall performance is substantially
better here, but inpainting detection remains weak at 28%, below pixel RBF's 38%
and the original baseline's 36%. These results do not establish independent-test
performance; the shared validation set has already been examined in earlier work.

## Measured runtime

- Pixel PCA50/RBF: refit 0.347s; prediction/scoring/metrics 20.977s.
- ResNet50/RBF: refit 0.287s; prediction/scoring/metrics 0.843s.

Additional preparation: pixel training preprocessing 42.23s;
pixel validation preprocessing 22.98s; validation ResNet
extraction process 24.71s (including interpreter/model
startup; actual extractor-reported work 18.14s). Training embeddings were reused, so
no second training extraction was performed. Complete run: 119.36s, including
shared integrity checks and artifact saving. Times are observed wall times, not stable
hardware benchmarks. The known 110-million-pixel training image produced a nonfatal
Pillow warning; every image was processed successfully.

## Leakage and preservation verification

- Zero overlapping source IDs, leakage-group IDs, image hashes, or sample IDs between
  training and validation. The approved split and manifest hashes are unchanged.
- PCA and StandardScaler each fit exactly 800 training samples; their means match
  the corresponding training-feature means. ResNet has no PCA.
- Neither transform's learned parameters changed during validation scoring.
- Both models' SVM fit_status=0, and saved fit shapes were checked after reloading.
- ResNet training/validation checkpoint hash, transforms, library versions, and
  frozen/eval state match. No encoder training or BatchNorm adaptation occurred.
- Each saved prediction CSV contains exactly the approved 200 validation sample IDs.
  Metrics were independently recomputed from those CSVs, without a second inference.
- Original baseline files, previous CV results, shared data metadata, training cache,
  and pretrained checkpoint hashes were preserved. No independent test images accessed.
- All 19 existing unit tests passed before the refit run.

Provenance scope: all 1,000 local images have verified official AniPrO filenames/source
IDs at revision 6741e22575b54f951881161506c48cb3665135d5. Exact upstream SHA-256,
dimensions, and RGB pixel identity were verified only for the earlier random sample
of 15 images, not all 1,000. This run's image-hash checks compare local images to the
local manifest; they are not new full upstream content verification. Artist-level
independence remains unverified.

## Saved artifacts

`pixel_rbf/` and `resnet_rbf/` each contain model.metrics.json, model.predictions.csv,
model.config.json, model.runtime.json, and model.verification.json. Common files:
comparison.csv, baseline_comparison.json, runtime.json, verification.json, and
artifact_audit.json.

Models (ignored by Git):

- outputs/selected_rbf_validation_seed42/pixel_rbf/model.joblib
- outputs/selected_rbf_validation_seed42/resnet_rbf/model.joblib
- Console log: outputs/selected_rbf_validation_seed42/run.log

Model bundles contain the fitted sklearn pipeline and configuration. The ResNet bundle
expects raw 2048D frozen embeddings, then applies its saved scaler and SVM. It does
not include a duplicate Torch checkpoint and must not be passed flattened RGB pixels
via the baseline's pixel-only predict_image helper. Extract the same frozen embeddings
first. Load trusted joblib files only.

Metric verification without training or inference:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.report --results results/selected_rbf_validation_seed42/pixel_rbf
.venv/Scripts/python.exe -m artwork_classifier.report --results results/selected_rbf_validation_seed42/resnet_rbf
```

Recorded experiment command (not rerun; the runner refuses existing output directories):

```powershell
.venv/Scripts/python.exe -m artwork_classifier.refit_selected_rbf --extractor-python "E:/Program Files/anaconda/python.exe"
```

No commits or pushes were made. The completed Part A README remains unchanged.
