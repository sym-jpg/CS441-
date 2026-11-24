# PCA100 + linear SVM baseline

## Scope and reproducibility

These are results from the approved AniPrO **validation set**, not an independent
final test set. The repository has no final-test data yet. The canonical stored
result is in [`results/baseline_linear_seed42`](../results/baseline_linear_seed42);
the most recent reproduction is in [`outputs/reproduction/baseline`](../outputs/reproduction/baseline).

| Item | Setting |
|---|---|
| Approved split | 800 train / 200 validation |
| Validation composition | 100 real, 50 inpainting, 50 text2image |
| Image features | EXIF-corrected RGB, alpha composited on white, stretched to 64x64, float32 / 255 |
| Classifier | PCA100 (randomized, seed 42), linear SVC, C=1 |
| Decision rule | AI-positive label 1; decision-score threshold 0 |
| Recorded training run | 64.43 s total; 2.31 s fit |
| Latest reproduction | 147.05 s total; 6.24 s fit |

Times are observed wall-clock measurements, not hardware benchmarks. The latest
reproduction used Python 3.13 and produced 48.0% validation accuracy versus
48.5% in the canonical saved record; this small difference is documented in the
reproduction comparison and does not change the stored canonical metrics below.
The audit records that validation image hashes were checked before fitting and
validation features were extracted after fitting; hash verification is not model
feature use.

## Canonical validation metrics

| Metric | Value |
|---|---:|
| Accuracy / balanced accuracy | 48.50% |
| AI precision | 48.48% |
| AI recall | 48.00% |
| AI F1 | 48.24% |
| ROC-AUC | 0.4895 |
| Human false-positive rate | 51.00% |

Confusion matrix (true rows, predicted columns; order Human, AI):

```text
[[49, 51],
 [52, 48]]
```

The SVM output is a **decision score**, not an AI probability. ROC-AUC uses the
continuous decision scores; the predicted label uses the zero threshold.

## Error review

The stored validation predictions contain 103 errors:

| Actual category | Validation count | False positives | False negatives | Recall |
|---|---:|---:|---:|---:|
| Human | 100 | 51 | 0 | — |
| Inpainting | 50 | 0 | 32 | 36% |
| Text-to-image | 50 | 0 | 20 | 60% |

[`baseline_validation_errors.csv`](./baseline_validation_errors.csv) lists each
false positive and false negative with its source ID and decision score. These
counts identify cases for review; they do not establish that a particular
format, style, or source caused the errors. Inspect the original items and
record any follow-up observations separately.

## Group-aware uncertainty

[`baseline_validation_summary.json`](./baseline_validation_summary.json)
contains percentile 95% intervals from 2,000 bootstrap replicates, resampling
the 196 validation `source_id` groups rather than individual images:

| Metric | Estimate | 95% cluster-bootstrap interval |
|---|---:|---:|
| Accuracy | 48.50% | 41.79%–55.50% |
| Balanced accuracy | 48.50% | 41.77%–55.47% |
| AI precision | 48.48% | 39.00%–58.59% |
| AI recall | 48.00% | 38.46%–58.16% |
| AI F1 | 48.24% | 39.57%–56.86% |
| Human false-positive rate | 51.00% | 41.12%–61.22% |
| ROC-AUC | 0.4895 | 0.4097–0.5680 |

These intervals are **descriptive validation uncertainty only**. This validation
set has been reused across experiments and model selection, so the intervals
are not an unbiased final-test confidence statement and do not account for
selection uncertainty. The current audit script estimates one model at a time;
paired confidence intervals for differences between models are not implemented.

## PCA reconstruction and SVM scores

PCA100 retains 80.49% of training variance. Mean validation pixel RMSE:

| Category | RMSE |
|---|---:|
| Human | 0.1437 |
| Inpainting | 0.1427 |
| Text-to-image | 0.1790 |

Pixel RMSE is not perceptual similarity.

![PCA reconstruction](./baseline_model_diagnostics/pca_reconstruction.svg)

SVM plot: `0` is the threshold; red outlines mark errors.

![SVM decision scores](./baseline_model_diagnostics/svm_validation_scores.svg)

Data: [`sample_diagnostics.csv`](./baseline_model_diagnostics/sample_diagnostics.csv),
[`diagnostics.json`](./baseline_model_diagnostics/diagnostics.json).

## Independent final test

No team-collected evaluation result is available. The course requires a
project-specific dataset collected by the team for final evaluation; keep these
reused AniPrO validation results separate from that evaluation. See the short
checklist in [`docs/final_test_protocol.md`](../docs/final_test_protocol.md).
