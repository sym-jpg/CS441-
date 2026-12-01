# CLIP Last-Block Fine-Tuning: First Paired Experiment

Fine-tuning the final visual Transformer block increased validation accuracy from
**75.5% to 76.5%** and AUROC from **0.7960 to 0.8347** relative to a matched
frozen-encoder control. It corrected **15** previously incorrect predictions but
introduced **13** new errors: a net gain of **2 correct images out of 200**.
This is a small observed improvement, not evidence of uniform or statistically
established superiority. Both runs completed five epochs on an RTX 3060 Laptop GPU.

## Data and experimental design

Both runs use the same official AniPrO seed-42 split:

| Partition | Human | AI inpainting | AI text-to-image | Total |
|---|---:|---:|---:|---:|
| Training | 400 | 200 | 200 | 800 |
| Validation | 100 | 50 | 50 | 200 |

Human is label 0; both AI subtypes are label 1. The split is source-disjoint,
with 762 training source groups and 196 validation source groups. The validation
set has been reused during project development. **These are validation results,
not results on a team-collected independent test set.**

The two configurations differ only in training mode and output path. Both use:

- OpenAI CLIP ViT-B/32 with L2-normalized 512-dimensional image embeddings.
- An identically initialized PyTorch `Linear(512, 1)` classification head.
- Four training views: canonical JPEG Q90, JPEG Q70, center crop, and simulated
  JPEG compression history; 3,200 views per epoch from 800 original images.
- Aspect-ratio sample weighting, weighted binary cross-entropy with logits,
  and a fixed sigmoid-score threshold of 0.5.
- AdamW; head learning rate 0.001, block learning rate 0.00001 when applicable,
  weight decay 0.01, gradient norm clipping at 1.0.
- Five fixed epochs, batch size 8, seed 42, FP32, and zero data-loader workers.
- Final-epoch evaluation only, with no validation-based checkpoint selection
  or threshold search in these runs.

| Mode | Trainable components | Trainable parameters |
|---|---|---:|
| Frozen control | Classification head only | 513 |
| Last-block fine-tuning | Final visual Transformer block and classification head | 7,088,385 |

In the fine-tuning run, the first 11 visual blocks, input embeddings, final
LayerNorm, and final projection remain frozen. The text encoder is not used.
The frozen control here is the matched **PyTorch** head, not the earlier
scikit-learn logistic-regression baseline. Their optimization and regularization
are different, even when their reported accuracy happens to match.

## Canonical validation results

All metrics below use the same 200 images under the canonical Q90 preprocessing.
AI is the positive class. Accuracy equals balanced accuracy because the binary
classes have equal validation counts. Changes in percentages are percentage points.

| Metric | Frozen control | Last-block fine-tuning | Change |
|---|---:|---:|---:|
| Accuracy / balanced accuracy | 75.50% | 76.50% | +1.00 pp |
| AUROC | 0.7960 | 0.8347 | +0.0387 |
| AI precision | 84.00% | 85.33% | +1.33 pp |
| AI recall | 63.00% | 64.00% | +1.00 pp |
| AI F1 | 72.00% | 73.14% | +1.14 pp |
| Human false-positive rate | 12.00% | 11.00% | -1.00 pp |
| Inpainting recall | 34.00% (17/50) | 38.00% (19/50) | +4.00 pp |
| Text-to-image recall | 92.00% (46/50) | 90.00% (45/50) | -2.00 pp |

Confusion matrices use true rows and predicted columns, ordered `[Human, AI]`:

```text
Frozen control:        [[88, 12], [37, 63]]
Last-block fine-tuning: [[89, 11], [36, 64]]
```

The larger AUROC increase indicates improved score ranking on this validation
set. At the fixed 0.5 threshold, the increase in correct classifications is small.
Inpainting remains difficult: fine-tuning still misses 31 of 50 inpainting images.

## Which predictions changed?

| Paired outcome | Images |
|---|---:|
| Both models correct | 138 |
| Frozen incorrect, fine-tuned correct | 15 |
| Frozen correct, fine-tuned incorrect | 13 |
| Both models incorrect | 34 |
| Total | 200 |

The control correctly classifies 138 + 13 = 151 images; the fine-tuned model
correctly classifies 138 + 15 = 153. Fine-tuning therefore trades some successes
for others rather than preserving all correct predictions and only fixing errors.

A descriptive paired source-group bootstrap used 10,000 replicates and seed 42.
Each replicate sampled the 196 validation source groups with replacement, retained
all images in each selected group, and computed the image-weighted accuracy
difference (fine-tuned minus frozen). The percentile 95% interval was
**-4.02 to +6.06 percentage points**, which includes zero. This is not evidence
of a statistically established accuracy improvement. It does not account for
training-seed variability, repeated use of validation, or model-selection uncertainty.
The interval was computed from the two local prediction CSVs.

## Training behavior and resource use

| Epoch | Frozen weighted training BCE | Fine-tuned weighted training BCE |
|---|---:|---:|
| 1 | 0.6733 | 0.5738 |
| 2 | 0.6373 | 0.3723 |
| 3 | 0.6112 | 0.2338 |
| 4 | 0.5908 | 0.1267 |
| 5 | 0.5749 | 0.0648 |

Fine-tuning fits the training data much more strongly, while its validation
accuracy gain is modest. This motivates checking generalization, but does not
by itself establish overfitting: validation was not measured at intermediate
epochs, so the best epoch and validation trajectory are unknown.

| Measurement | Frozen control | Last-block fine-tuning |
|---|---:|---:|
| Recorded training and evaluation wall time | 522.62 s | 531.05 s |
| PyTorch peak allocated CUDA memory | 378.53 MiB | 465.44 MiB |

Times exclude initial data preflight and backbone loading. Memory is PyTorch's
peak allocated memory, not total GPU usage reported by `nvidia-smi`; CUDA context,
reserved memory, and other processes may add overhead. These are single-run
observations, not a general performance benchmark.

## Paired input stress tests

Each fitted model was evaluated on the same validation images with alternate
preprocessing, without retraining. Flip rate is relative to that model's own
canonical predictions.

| Input view | Frozen accuracy | Fine-tuned accuracy | Frozen human FPR | Fine-tuned human FPR | Frozen flip rate | Fine-tuned flip rate |
|---|---:|---:|---:|---:|---:|---:|
| Canonical Q90 | 75.50% | 76.50% | 12% | 11% | — | — |
| JPEG Q70 | 73.50% | 76.50% | 24% | 11% | 10% | 6% |
| Center crop | 75.50% | 75.00% | 17% | 17% | 10% | 12.5% |
| No extra JPEG encoding | 72.50% | 70.50% | 9% | 6% | 7% | 12% |
| Simulated JPEG history | 74.50% | 75.50% | 21% | 18% | 8% | 7% |

Fine-tuning improves some compression conditions but not all input changes.
Without extra JPEG encoding, its AI recall falls to 47% and text-to-image recall
to 68%, compared with 64% and 90% under canonical preprocessing. Lower human FPR
in that condition comes with more missed AI images. Crop sensitivity also remains.
These results do not support a claim of universally improved robustness.

## Verification and saved artifacts

The supplied runs both report `state: complete`. A read-only post-run audit:

- Matched both manifest and split hashes against the repository's official files.
- Verified exactly the 200 official validation IDs, with matching labels, source
  IDs, categories and original formats, and no duplicated prediction IDs.
- Checked that every saved predicted label agrees with its score at threshold 0.5.
- Recomputed all saved validation metrics, subgroup metrics and paired stress
  metrics from prediction CSVs, matching the stored results within tolerance.
- Confirmed configuration equality except for mode and output path.

The original configuration, parameter lists, training history, status, metrics,
prediction CSVs and comparison audit remain local and are not published in this
commit. The `last.pt` files, raw images and pretrained weights are also not
included. The tables above summarize the verified records.
See [fine-tuning guide](../../clip_baseline/FINETUNE.md) for reproduction and
checkpoint requirements.

## Limitations and current conclusion

This first paired experiment uses one training seed and a reused AniPrO validation
set. There are no team-collected test results. Original file format strongly
correlates with labels: all AI images are PNG, while human images include both
JPEG and PNG. Shared re-encoding does not guarantee removal of compression history
or other shortcuts. Source grouping does not establish artist-level independence.

The supported conclusion is a **small observed canonical accuracy improvement,
improved AUROC, and mixed robustness effects**. Further evidence would require
repeated paired runs and evaluation on independently collected data after fixing
the model-selection procedure. These follow-up experiments are not included here.
