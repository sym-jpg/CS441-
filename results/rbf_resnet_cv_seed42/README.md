# Training-only pixel RBF and frozen ResNet50 comparison

Only the 800 official training images were used. The official 200-image validation
set and independent test images were not accessed or evaluated. Original baseline,
manifest, split, source files, and shared artifacts were preserved, with hash checks.

## Methods and selection

The exact previous five-fold assignments were preserved at
`results/experiment_archive/linear_cv_seed42/cv_assignments.csv` and reused by sample
ID. Each fold contains 640 fit images and 160 heldout images (80 Human, 40 inpainting,
40 text2image). Source IDs, leakage groups, and duplicate hashes are disjoint. Seed
42 and serial fitting (n_jobs=1) were used throughout.

- Reference: original 64x64 RGB features, PCA100, linear SVM C=1, evaluated on these
  training folds. Its scores reproduce the previous CV experiment exactly.
- Pixel RBF: unchanged original image_features preprocessing and /255 pixel features;
  PCA50, C=[0.1,1,10], gamma=[scale,0.001,0.01]. Fresh PCA fits within each training
  fold; no new pixel scaler was introduced.
- ResNet50: torchvision IMAGENET1K_V2, final fc replaced by Identity, 2048 features
  after global average pooling. All weights frozen, eval mode including BatchNorm,
  and torch.inference_mode. Official weights.transforms(): resize232, center-crop224,
  bilinear interpolation, ImageNet channel normalization. RGB conversion, EXIF
  orientation, and white alpha compositing are retained. The frozen mapping is
  data-independent, so the single 800-row cache can be shared across CV folds.
- ResNet SVMs: no PCA; StandardScaler fits only the 640 training-fold embeddings.
  Linear SVM uses C=[0.1,1,10]; RBF uses the same nine C/gamma combinations above.

The official transform/weight specification is documented at
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html.

Models were selected solely by mean CV balanced accuracy. Ties use grid order
(ascending C, then scale/0.001/0.01). Linear ResNet settings tie at all three C values;
C=0.1 is selected. RBF ResNet C=1 and C=10 with gamma=scale tie at 64.375%; C=1 is
selected. No winning model was refitted/persisted and no final holdout evaluation
was performed; this saves disk and retains the training-only evaluation boundary.

## Measured comparison

Scores are five-fold means; balanced accuracy includes population standard deviation
(ddof=0), in percentage points. Accuracy, balanced accuracy, F1 and human FPR are
percentages; AUROC is on [0,1]. Grid runtime sums all candidate five-fold fits/scoring,
excluding shared preprocessing/extraction. Individual runtimes are in cv_results.csv.

| Representation / SVM | Selected C, gamma | Accuracy | Balanced accuracy +/- SD | AI F1 | AUROC | Human FPR | Grid CV seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| Original pixel baseline (PCA100, linear) | 1, not applicable | 51.375 | 51.375 +/- 2.995 | 49.036 | 0.5315 | 44.250 | 19.72 |
| Original pixels (PCA50, RBF) | 1, 0.001 | 56.750 | 56.750 +/- 1.829 | 55.691 | 0.6038 | 41.250 | 89.52 |
| Frozen ResNet50 + linear SVM | 0.1, not applicable | 63.375 | 63.375 +/- 2.222 | 63.439 | 0.6876 | 36.750 | 3.16 |
| Frozen ResNet50 + RBF SVM | 1, scale | 64.375 | 64.375 +/- 3.036 | 62.392 | 0.6899 | 30.500 | 14.33 |

The best CV balanced accuracy is 64.375% for ResNet50/RBF: +13.000 percentage points
against the same-fold original baseline settings (51.375%). Pixel RBF improves by
5.375 points; ResNet50/linear improves by 12.000 points. ResNet50/linear has the
highest F1 among these selected family representatives. These are preliminary CV
selection results, not an independent estimate after model selection.

The original 48.5% baseline was measured previously on validation; it is historical
context, not directly comparable to the CV scores above. Validation was not revisited.

## Runtime, storage, and cleanup

- Pixel preprocessing once: 47.25 seconds.
- Frozen ResNet50 extraction once: 51.76 seconds on
  NVIDIA GeForce RTX 3060 Laptop GPU (cuda:0), batch16, float32.
- Complete experiment wall time: 238.30 seconds.
- Reused the existing CUDA torch2.5.1+cu121 / torchvision0.20.1+cu121 installation;
  no PyTorch or CUDA software was installed. Full environments are in environment.json.
- One official weight checkpoint was downloaded after checking existing caches:
  data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth (102,540,417 bytes). SHA-256:
  11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca.
- One float32 feature cache: data/cache/resnet50_train/features.npy, shape(800,2048),
  6,553,728 bytes including NPY header (~6.25 MiB). Index and extraction metadata
  preserve row order and provenance. No duplicate feature arrays or fold-model files
  were written. Both weights and features are ignored by Git.
- Deleted results/preliminary_linear_cv_seed42 and outputs/preliminary_linear_cv_seed42
  after preserving their fold assignments, nine-row CV table, and lightweight summary
  in results/experiment_archive/linear_cv_seed42.
- Deleted logical bytes: 2,902,933; preserved archive bytes:
  38,348; net recovered: 2,864,585
  bytes (~2.73 MiB). Physical free-space changes
  can differ because of filesystem compression and unrelated activity. New feature
  caches/weights are separate storage costs, not counted as recovered experiment files.

The known 110-million-pixel image produced a nonfatal Pillow size warning in both
preprocessing environments; all 800 images were processed successfully. No corruption
or fitting errors occurred. All 19 unit tests passed. Artifact verification recomputed
all 22 candidate means/SDs from 110 fold records and all selected-model fold metrics
from saved training OOF predictions. Original tracked/shared and baseline-output file
hashes remained unchanged.

## Files and reproduction

- cv_results.csv: all 22 configurations, all seven metrics with means/SDs and runtime.
- cv_fold_scores.csv: all 110 fold records.
- comparison.csv and selection.json: selected family representatives and comparison.
- *_selected_oof.csv: training-only out-of-fold predictions for each selected family.
- config.json, environment.json, feature_extraction.json, runtime.json: exact setup.
- verification.json, artifact_audit.json, cleanup.json: checks and storage accounting.
- Console output: outputs/rbf_resnet_cv_seed42/run.log. No trained SVM/model binaries.

The feature extractor is standalone so existing GPU software can be reused while
keeping the project's lightweight baseline environment unchanged. The existing
checkpoint must be present; extraction refuses to silently download another model.
With the same images and preserved fold index, the runner command is:

```powershell
.venv/Scripts/python.exe -m artwork_classifier.compare_features --extractor-python "E:/Program Files/anaconda/python.exe"
```

The runner refuses to overwrite existing result directories. The cache's row index,
weight hash, frozen/eval state, dimensions, and dtype are checked before reuse. No
commits, pushes, or changes to the completed Part A README were made.
