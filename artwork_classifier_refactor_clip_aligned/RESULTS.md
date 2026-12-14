# CLIP-Aligned Legacy Classifiers: Validation Results

Four legacy pixel and frozen ResNet50 classifiers were retrained with the
`canonical` image view from `clip_baseline.images`. On the 200-image official
validation partition, the best legacy result was **70.00% balanced accuracy**
for both ResNet models. The RBF ResNet had the highest legacy AUROC (**0.7905**)
and the lowest human false-positive rate (**18%**). The pixel baseline was near
chance. These are validation results, not independent test estimates.

Human artwork is label 0. AI inpainting and text-to-image artwork are label 1.
The validation set contains 100 human and 100 AI images, including 50 examples
from each AI subtype.

## Dataset and split

The run used the same official seed 42 split as the CLIP baseline: 800 training
images and 200 validation images. The training partition has 400 human, 200
inpainting, and 200 text-to-image images; the validation partition has 100,
50, and 50, respectively. The split is marked `official` in `run.json`.

The validation images include 74 original JPEGs and 126 PNGs. All 74 JPEGs are
human images; the PNGs include 26 human and 100 AI images. This file-format
imbalance is a potential shortcut in this dataset and limits how broadly these
metrics should be interpreted.

## Method

The aligned workflow calls `clip_baseline.images.image_views` for its input
views. The canonical view applies EXIF orientation, aspect-preserving bicubic
resize, letterboxing to 224×224 with padding color `(123, 117, 104)`, and a JPEG
Q90 round trip. Pixel models then resize that view to 64×64 with Lanczos and
flatten RGB values to `[0, 1]`. ResNet models apply the ImageNet V2 ResNet50
transform and use the frozen 2048-dimensional representation.

Each training image contributes one canonical row. The classifiers use no
sample weights or view augmentation. The legacy model configurations were
retained:

| Model | Feature reduction | SVM | Settings |
|---|---|---|---|
| `pixel_baseline` | PCA 100 | Linear | `C=1` |
| `pixel_rbf` | PCA 50 | RBF | `C=1`, `gamma=0.001` |
| `resnet_linear` | StandardScaler, no PCA | Linear | `C=0.1` |
| `resnet_rbf` | StandardScaler, no PCA | RBF | `C=1`, `gamma=scale` |

PCA and SVM use seed 42. All four models were scored on the same five
validation views: `canonical`, `jpeg70`, `center_crop`, `lossless`, and
`jpeg_history`. Canonical is the primary result; the other views are paired
sensitivity checks.

## Canonical validation results

Metrics use the fixed SVM decision boundary of zero. AUROC uses continuous
decision scores. Confusion matrices use true rows and predicted columns ordered
`[Human, AI]`.

| Model | Accuracy / balanced accuracy | AI precision | AI recall | AI F1 | AUROC | Human FPR | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Pixel PCA100 + linear SVM | 50.50% | 50.52% | 49.00% | 49.75% | 0.4938 | 48% | `[[52, 48], [51, 49]]` |
| Pixel PCA50 + RBF SVM | 60.00% | 60.64% | 57.00% | 58.76% | 0.5849 | 37% | `[[63, 37], [43, 57]]` |
| ResNet50 + linear SVM | 70.00% | 71.28% | 67.00% | 69.07% | 0.7544 | 27% | `[[73, 27], [33, 67]]` |
| ResNet50 + RBF SVM | 70.00% | 76.32% | 58.00% | 65.91% | **0.7905** | **18%** | `[[82, 18], [42, 58]]` |
| CLIP ViT-B/32 + logistic regression* | **75.50%** | **82.28%** | 65.00% | **72.63%** | 0.8150 | 14% | `[[86, 14], [35, 65]]` |

AI subtype recall on the canonical view:

| Model | Inpainting (50) | Text-to-image (50) |
|---|---:|---:|
| Pixel PCA100 + linear SVM | 40% | 58% |
| Pixel PCA50 + RBF SVM | 40% | 74% |
| ResNet50 + linear SVM | 46% | 88% |
| ResNet50 + RBF SVM | 34% | 82% |
| CLIP ViT-B/32 + logistic regression* | 38% | 92% |

\* CLIP row is the final result reported in [`clip_baseline/README.md`](../clip_baseline/README.md), included as context. It uses the same official validation partition and canonical view, but a different training recipe: four training views and aspect-ratio/class weighting. The aligned legacy models use one training view and no sample weights. This is therefore a comparison of complete methods as trained, not a controlled experiment isolating the effect of the feature representation or classifier.

The ResNet RBF model is the strongest legacy model by AUROC and human FPR. The
linear ResNet has higher AI recall (67% versus 58%), while the RBF ResNet makes
fewer false AI predictions among human images. Both ResNet models perform much
better than the pixel models on this validation set. The two ResNet models tie
on balanced accuracy, so their operating tradeoff depends on the cost of missed
AI images versus false alarms on human art.

## Paired view sensitivity

Each entry below is `balanced accuracy / AUROC / human FPR / prediction flip
rate`. Flip rate is the fraction of validation images whose predicted label
changes from that model's canonical prediction.

| Model | JPEG Q70 | Center crop | Lossless | JPEG history |
|---|---|---|---|---|
| Pixel PCA100 + linear SVM | 50.50% / 0.4935 / 48% / 0.0% | 57.00% / 0.5567 / 42% / 23.5% | 50.00% / 0.4934 / 49% / 0.5% | 50.50% / 0.4937 / 48% / 0.0% |
| Pixel PCA50 + RBF SVM | 60.00% / 0.5852 / 37% / 0.0% | 59.00% / 0.5731 / 37% / 16.0% | 60.00% / 0.5855 / 37% / 0.0% | 60.00% / 0.5858 / 37% / 0.0% |
| ResNet50 + linear SVM | 67.50% / 0.7393 / 32% / 12.5% | 66.00% / 0.6815 / 37% / 19.0% | 72.50% / 0.7368 / 25% / 8.5% | 71.50% / 0.7631 / 27% / 7.5% |
| ResNet50 + RBF SVM | 69.00% / 0.7613 / 13% / 7.0% | 69.00% / 0.7519 / 27% / 14.0% | 71.00% / 0.7792 / 20% / 5.0% | 69.00% / 0.7854 / 17% / 4.0% |

The pixel models barely change under JPEG re-encoding but are more sensitive to
the center crop, especially the linear baseline. The ResNet predictions change
more across views; the RBF ResNet has the lowest flip rates among the ResNet
models. These checks describe sensitivity to these specific transformations,
not robustness to arbitrary distribution shifts.

## Limitations

- These models were evaluated on the repeatedly used official validation set.
  The results are not an independent estimate of future test performance.
- The CLIP and aligned legacy runs use different view augmentation and weighting
  policies, so their score difference cannot be attributed to architecture
  alone.
- The validation set has no original AI JPEG images, and all human JPEGs share
  the same class label. The format breakdown cannot determine whether a model
  relies on file format or related image artifacts.
- The five-view evaluation reuses the same 200 source images. It measures
  paired sensitivity to the listed preprocessing changes, not extra independent
  samples.

## Artifacts and reproduction

The fitted model bundles and source predictions are in the Git-ignored
`outputs/legacy_clip_aligned/` directory:

```text
outputs/legacy_clip_aligned/
  run.json
  pixel_baseline/{model.joblib,metrics.json,predictions.csv}
  pixel_rbf/{model.joblib,metrics.json,predictions.csv}
  resnet_linear/{model.joblib,metrics.json,predictions.csv}
  resnet_rbf/{model.joblib,metrics.json,predictions.csv}
```

The run records the official split and manifest hashes, training policy, model
settings, and ResNet preprocessing details. To reproduce the run, use a fresh
output directory:

```powershell
python -m artwork_classifier_refactor_clip_aligned `
  --output outputs/reproduction/legacy_clip_aligned `
  --device cpu
```
