# Refactoring the artwork classifier

The refactor reorganized the code while preserving the algorithms, features
and hyperparameters. It requires Python 3.11 or later for `hashlib.file_digest`.

The paths below are relative to `artwork_classifier_refactor/`. To use
the short module names from the repository root, set
`$env:PYTHONPATH = 'artwork_classifier_refactor'` in PowerShell or
`export PYTHONPATH=artwork_classifier_refactor` in Bash. To use the package
in a separate project, copy the entire `artwork_classifier/` directory to
that project's root. The `tests/` directory is optional.

## 1. Package layout

```text
artwork_classifier/
  config.py              Seed, image size, categories, default paths and expected counts
  cli.py / __main__.py   Entry points for prepare, smoke, train and predict
  data/
    io.py                SHA-256 and CSV/JSON input and output
    manifest.py          Scan data/raw and build the manifest
    split.py             Group connected source IDs, group IDs and file hashes
    partition.py         Check split approval, partition integrity and leakage
    prepare.py           Implement the prepare command
    provenance.py        Map AniPro filenames to source IDs
  features/
    pixels.py            Apply EXIF orientation, composite on white, convert to RGB,
                         resize to 64 x 64 pixels and divide by 255
    resnet_extract.py    Standalone frozen ResNet50 extractor for a PyTorch environment
  models/
    pipeline.py          PCA or StandardScaler with SVC, family registry and model I/O
  evaluation/
    metrics.py           Compute classification metrics
    verify.py            Recompute and verify saved metrics
    bootstrap_audit.py   Compute bootstrap intervals grouped by source
    diagnostics.py       Generate SVGs of PCA reconstructions and SVM scores
  experiments/
    common.py            Protect files, audit fitting, run CV and write results
    cv.py                Build, verify and reload archived folds
    embeddings.py        Run the extractor and validate the ResNet cache and index
    baseline.py          Implement smoke and train
    tune_linear.py       Cross-validate nine linear PCA/SVM configurations
    compare_features.py  Compare pixel and ResNet50 features on fixed folds
    refit_selected.py    Refit the two selected models and evaluate each once
tests/test_smoke.py      End-to-end tests with synthetic data
```

## 2. Migration guide

| Original file | Current location |
| --- | --- |
| `__main__.py` | `cli.py`, `data/prepare.py` and `experiments/baseline.py`. The entry point remains in `__main__.py`. |
| `dataset.py` | `config.py`, `data/io.py`, `data/manifest.py`, `data/split.py` and `data/partition.py` |
| `preprocessing.py` | `features/pixels.py` |
| `model.py` | `models/pipeline.py` |
| `evaluation.py` | `evaluation/metrics.py` |
| `report.py` | `evaluation/verify.py` |
| `prediction_audit.py` | `evaluation/bootstrap_audit.py` |
| `model_diagnostics.py` | `evaluation/diagnostics.py` |
| `provenance.py` | `data/provenance.py` |
| `extract_resnet.py` | `features/resnet_extract.py`, unchanged |
| `tune_linear.py` | `experiments/tune_linear.py` |
| `compare_features.py` | `experiments/compare_features.py` |
| `refit_selected_rbf.py` | `experiments/refit_selected.py` |

Use the following module names after `python -m`. The `artwork_classifier`
commands `prepare`, `smoke`, `train` and `predict` are unchanged.

| Original module | Current module |
| --- | --- |
| `artwork_classifier.tune_linear` | `artwork_classifier.experiments.tune_linear` |
| `artwork_classifier.compare_features` | `artwork_classifier.experiments.compare_features` |
| `artwork_classifier.refit_selected_rbf` | `artwork_classifier.experiments.refit_selected` |
| `artwork_classifier.report` | `artwork_classifier.evaluation.verify` |
| `artwork_classifier.prediction_audit` | `artwork_classifier.evaluation.bootstrap_audit` |
| `artwork_classifier.model_diagnostics` | `artwork_classifier.evaluation.diagnostics` |
| `artwork_classifier.provenance` | `artwork_classifier.data.provenance` |

The original `.joblib` files contain only scikit-learn objects. Moving the
project modules does not affect how those models are loaded.

## 3. Shared implementation

Four scripts previously repeated the same approval checks, file hashing,
fold construction, leakage checks, training-only fit audits and validation
loops. The shared implementations now live in `experiments/common.py`,
`experiments/cv.py` and `experiments/embeddings.py`. They also write the
configuration, runtime, verification, metrics and prediction files.

The `FAMILIES` registry in `models/pipeline.py` replaces the
`family.startswith("pixel")` branch in the original feature pipeline.

## 4. Changes in behavior

1. The experiment scripts accept `--expected-train` and `--expected-validation`
   with defaults of 800 and 200. Fold validation checks for leakage and ensures
   that every image is held out exactly once. Fold sizes can differ from the
   previous fixed counts of 640 and 160.
2. `refit_selected` reads C and gamma from the cross-validation output
   `selection.json`. The recorded selections still use C=1 and gamma=0.001
   or `scale`, depending on the model.
3. `compare_features` applies the same approval check as the other scripts,
   including `provenance_confirmed == True`.
4. Explicit exceptions replace assertions. If protected files change, the
   error lists their names.
5. Fit audits use `fit_sample_count`, `transform_mean_matches_fit_features`
   and `transform_mean_max_absolute_error`. The `*.metrics.json` files
   include verification when available. Existing consumers can still read
   `selection.json`, `cv_results.csv`, `cv_assignments.csv` and the
   `embedding_cache_sha256` field in `verification.json`.
6. In the `cv_results.csv` produced by `compare_features`, `runtime_seconds`
   sums the five fold runtimes. The earlier wall-clock measurement included
   a small amount of overhead.
7. `tune_linear` skips the optional baseline comparison when
   `results/baseline_linear_seed42` is missing.
8. `predict_image` raises an error for ResNet models. The former pixel
   fallback produced invalid predictions for those models.
9. Prediction CSVs use a consistent column order. Readers that select
   columns by name continue to work.
10. The package locates the extractor relative to its own directory and
    always passes `--expected-count`.

## 5. Extending the package

- For a new feature representation, add a module under `features/` that
  returns an array with shape `(N, D)`.
- For a new model family, add an entry to `FAMILIES` in `models/pipeline.py`.
- For a new experiment, add a script under `experiments/` and reuse
  `common.cross_validate`, `cv.load_folds` and `common.write_run_files`.

## 6. Original verification results

The original and refactored implementations ran on the same 450 synthetic
images. Each of 150 sources contributed one human JPEG, one inpainting PNG
and one text-to-image PNG.

| Check | Result |
| --- | --- |
| `prepare` | The manifest and provisional split matched byte for byte. |
| `train` and `predict` | Metrics, predictions, verification, metadata and single-image outputs matched. |
| `tune_linear` | The nine rows of `cv_results.csv`, 45 rows of `cv_fold_results.csv`, fold assignments, validation predictions, metrics and `baseline_comparison.json` matched. |
| `compare_features` | The 22 rows of `cv_results.csv`, 110 rows of `cv_fold_scores.csv`, four `*_selected_oof.csv` files and `selection.json` matched. |
| `refit_selected` | Validation metrics, predictions and resolved gamma values matched for both models. Configuration differences were limited to the fields described in Section 4. |
| `verify`, `bootstrap_audit` and `diagnostics` | All three tools read the refactored outputs successfully. |
| `tests/test_smoke.py` | All three tests passed. |

The original verification environment lacked PyTorch and the team's real
images. A substitute extractor exercised the embedding cache, index and
metadata checks. The standalone `features/resnet_extract.py` file was
identical to its predecessor, but that comparison did not exercise actual
ResNet extraction. For a migration using real data, verify extraction and
compare `smoke` and `tune_linear` against the archived results, such as
`results/preliminary_linear_cv_seed42`, before retiring the old files.
