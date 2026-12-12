# Original-format diagnostics

These diagnostics use only saved validation predictions from the six completed Q90/Q75 models. No image model was fitted, no threshold was changed, and no independent test images were evaluated. A format-only reference was computed from training-label frequencies, without validation-label selection.

Open [report.html](report.html) for a concise table of all four training/validation quality combinations for each of the three model families. Each subgroup cell shows accuracy, error rate and mean AI margin; the second table shows fixed-model flip rates and signed/absolute score changes.

## Data and baseline

Actual original formats were rechecked with Pillow against bytes and manifest hashes for all 1000 images; the 750 retained original records were also checked against the original dataset manifest. Filename extensions were not used as classification features.

- Training: 298 JPEG human, 102 PNG human, 400 PNG AI.
- Validation: 75 JPEG human, 25 PNG human, 100 PNG AI.
- The training-only format reference estimates P(AI | JPEG)=0 and P(AI | PNG)=400/502=0.796812749. At threshold 0.5 it classifies original JPEG as Human and original PNG as AI.
- Validation accuracy/balanced accuracy=87.5%, AI recall=100%, human recall=75%, human FPR=25%, F1=0.888889, AUROC=0.875, confusion matrix [[75,25],[0,100]]. This is invariant across Q90/Q75 combinations because its input is the original format, not the transformed encoding.
- Subgroup accuracies: JPEG human=100%, PNG human=0%, PNG AI=100%. Mean empirical AI frequencies are 0, 0.796812749 and 0.796812749. These frequencies are not SVM margins or calibrated probabilities.

## Compression and interpretation

Fixed-model Q90-to-Q75 validation flip rates (Q90-trained / Q75-trained): pixel linear 0% / 0%; pixel RBF 0% / 0.5%; ResNet RBF 4.5% / 6%. Overall mean signed score changes are -0.000198 / -0.000767, -0.000905 / -0.001074, and -0.067203 / -0.042329, respectively. Mean absolute changes are 0.003894 / 0.003833, 0.002082 / 0.002148, and 0.105681 / 0.094578. Compare score changes within a fixed model, not raw margin magnitudes across models.

The format-only reference demonstrates original-format/label correlation. It is an oracle side-channel reference that explicitly receives metadata; the SVM image pipelines do not receive that metadata feature. The Q90-trained ResNet correctly classifies 96% of originally PNG human images at Q90 and 92% at Q75, unlike the format rule's 0%. It therefore does not simply implement the same deterministic format rule. This does not rule out residual shortcut use.

Paired JPEG interventions directly show sensitivity to final compression. Subgroup gaps do not identify a causal mechanism: content, resolution, source and previous encoding history can differ by subgroup. Prior JPEG traces can remain after common Q90/Q75 encoding. No content-matched causal shortcut experiment was performed, and format bias has not been shown to be eliminated. PNG-human validation contains only 25 images, so one classification changes its rate by four percentage points.

## Files and reproduction

- `subgroups.csv`: 36 subgroup records, with counts, errors, accuracy and mean AI margin.
- `paired_changes.csv`: 24 fixed-model paired records, including all images and each subgroup, signed/absolute score shifts, flip counts and corrected/harmed predictions.
- `overall.json`: all twelve original overall evaluations, recomputed from saved predictions.
- `format_only_baseline.json` and `format_only_predictions.csv`: training-derived format reference and 200 validation predictions.
- `actual_original_formats.csv`: observed formats and byte identities.
- `verification.json`: checksums, data joins, preservation checks and diagnostic runtime.

Reproduce into a NEW directory:

```powershell
.venv-format/Scripts/python.exe -m experiments.diagnose_jpeg_formats --output results/jpeg_quality_format_diagnostics_reproduction
```

The six models and all 77 previously sealed artifacts were hash-checked before and after analysis. All were unchanged. Twelve relevant tests passed in 3.43 seconds; diagnostic calculations and metadata verification took 20.58 seconds.

## Prepared independent-test command — not executed

The original `test_workflow.evaluate_test` assumes default Q90 views and expects older representation metadata. It cannot directly score these six newer bundles under paired Q90/Q75. The new `experiments.evaluate_jpeg_independent` adapter loads the six existing models, verifies their sealed hashes and preprocessing, reuses configuration-separated features, and calls only `decision_function` at threshold zero. Its extraction uses the matching local ResNet checkpoint and refuses a missing or mismatched checkpoint instead of downloading one.

The current partial independent set was not read or scored. Do not present it as the full planned 200-image set. The prepared script defaults to the previously documented full-set expectation of 200 images (100 human, 100 AI). If the agreed complete inventory differs, document that protocol before explicitly changing the count arguments; do not lower counts merely to admit the partial set.

After the complete inventory has been reviewed, supply a separate CSV with unique `sample_id`, relative `path`, binary `label` and `sha256` columns. Optional `source_id` and `category` columns preserve source/subtype detail. Put a JSON sidecar with the same stem beside it, recording `status: "complete_verified_independent_test"`, `completeness_reviewed: true`, the actual `manifest_sha256`, and `expected_count: 200`. Count checks and a status tag are safeguards, not independent proof of completeness; they must reflect the real inventory review. Do not fabricate metadata for the incomplete set.

From the repository root, the prepared command is:

```powershell
./results/jpeg_quality_format_diagnostics_seed42_run1/independent_test_command.ps1 -CompleteTestRoot 'PATH_TO_REVIEWED_COMPLETE_TEST_SET' -CompleteTestManifest 'PATH_TO_REVIEWED_COMPLETE_TEST_MANIFEST.csv'
```

The adapter refuses missing/unreviewed metadata, count mismatches, checksum mismatches, duplicate sample IDs, out-of-root paths, byte/pixel duplicates within the test set or with any of the 1000 AniPrO reference images, and supplied source IDs overlapping the reference. Missing source IDs and near duplicates remain provenance limitations; zero hash overlap does not prove complete semantic/source independence. The adapter does not tune, select models, fit PCA/scalers/SVMs, or change existing models. It scores all six fixed models on both qualities and saves results in a new output directory.
