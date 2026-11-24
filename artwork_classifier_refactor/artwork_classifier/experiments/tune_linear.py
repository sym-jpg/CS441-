"""Nine fixed linear PCA/SVM configurations; training-only grouped CV, serial fits.

Selection uses CV only. Validation images are loaded once, after selection and the full refit.
Run: python -m artwork_classifier.experiments.tune_linear
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import (CV_FOLDS, DEFAULT_MANIFEST, DEFAULT_OFFICIAL_SPLIT, DEPENDENCIES, EXPECTED_TRAIN,
                      EXPECTED_VALIDATION, IMAGE_SIZE, PREPROCESSING_DESCRIPTION, SEED)
from ..data.io import read_json, sha256, write_csv, write_json
from ..data.partition import load_partition, require_official_split
from ..evaluation.metrics import evaluate
from ..features.pixels import load_features
from ..models.pipeline import make_pipeline, save_model
from . import cv
from .common import (category_arrays, cross_validate, fit_with_audit, mean_std, prediction_rows,
                     refuse_overwrite, snapshot_hashes, verify_snapshot, write_run_files)

PCA_GRID = (50, 100, 200)
C_GRID = (0.1, 1.0, 10.0)
CV_METRICS = ("accuracy", "balanced_accuracy", "f1")
COMPARED = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "human_fpr")
PROTECTED_DIRECTORIES = ("results/baseline_linear_seed42", "outputs/baseline_linear_seed42",
                         "data/manifests", "data/splits")


def best_configuration(results):
    # Deterministic first-in-grid tie break: ascending PCA, then ascending C.
    return max(results, key=lambda r: r["mean_cv_balanced_accuracy"])


def run_grid(features, labels, categories, folds, directory):
    """Cross-validate every (components, C). Writes cv_results.csv / cv_fold_results.csv as it goes."""
    results, fold_results, audits = [], [], []
    for components in PCA_GRID:
        for c in C_GRID:
            candidate_start = perf_counter()
            run = cross_validate(lambda: make_pipeline(components, kernel="linear", c=c, seed=SEED),
                                 features, labels, categories, folds, hash_features=True,
                                 announce=lambda n, m: print(
                                     f"PCA={components} C={c:g} fold={n}/{len(folds)} balanced_accuracy={m['balanced_accuracy']:.4f}", flush=True))
            for fold in run.folds:
                fold_results.append({"components": components, "C": c, "fold": fold["fold"],
                    **{m: fold["metrics"][m] for m in CV_METRICS}, "fit_seconds": fold["fit_seconds"],
                    "score_seconds": fold["score_seconds"], "total_seconds": fold["total_seconds"]})
                audits.append({"components": components, "C": c, "fold": fold["fold"], **fold["audit"]})
            result = {"components": components, "C": c, "kernel": "linear"}
            for metric in CV_METRICS:
                result[f"mean_cv_{metric}"], result[f"std_cv_{metric}"] = mean_std([f["metrics"][metric] for f in run.folds])
            fit_mean, fit_std = mean_std([f["fit_seconds"] for f in run.folds])
            result.update(runtime_seconds=perf_counter() - candidate_start, mean_fit_seconds=fit_mean, std_fit_seconds=fit_std)
            results.append(result)
            write_csv(directory / "cv_results.csv", results, list(results[0]))
            write_csv(directory / "cv_fold_results.csv", fold_results, list(fold_results[0]))
    return results, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/preliminary_linear_cv_seed42"))
    parser.add_argument("--model", type=Path, default=Path("outputs/preliminary_linear_cv_seed42/model.joblib"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", type=Path, default=DEFAULT_OFFICIAL_SPLIT)
    parser.add_argument("--expected-train", type=int, default=EXPECTED_TRAIN)
    parser.add_argument("--expected-validation", type=int, default=EXPECTED_VALIDATION)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    directory, model_path = root / args.output_dir, root / args.model
    manifest, split = root / args.manifest, root / args.split
    refuse_overwrite(directory, model_path)
    directory.mkdir(parents=True)
    start, started_at = perf_counter(), datetime.now(timezone.utc).isoformat()
    require_official_split(manifest, split)
    before = snapshot_hashes(root, directories=[d for d in PROTECTED_DIRECTORIES if (root / d).exists()])

    print("Checking and preprocessing the training images only...", flush=True)
    training = load_partition(root, manifest, split, "train")
    if len(training) != args.expected_train:
        raise ValueError(f"Expected {args.expected_train} training rows, found {len(training)}")
    phase = perf_counter()
    features = load_features(training, root, size=IMAGE_SIZE)
    preprocessing_seconds = perf_counter() - phase
    labels, categories = category_arrays(training)
    folds = cv.make_folds(training)
    write_csv(directory / "cv_assignments.csv", cv.assignment_rows(training, folds),
              ["sample_id", "source_id", "category", "heldout_fold"])

    cv_start = perf_counter()
    results, audits = run_grid(features, labels, categories, folds, directory)
    cv_seconds = perf_counter() - cv_start
    selected = best_configuration(results)
    print("Selected solely from CV: " + json.dumps(selected), flush=True)
    write_json(directory / "selection.json", {"criterion": "mean_cv_balanced_accuracy",
        "tie_break": "first in ascending PCA then C grid", "selected": selected,
        "validation_images_loaded_at_selection": False})

    phase = perf_counter()
    pipeline = make_pipeline(selected["components"], kernel="linear", c=selected["C"], seed=SEED)
    refit_audit = fit_with_audit(pipeline, features, labels, hash_features=True)
    refit_seconds = perf_counter() - phase
    del features
    # First validation image access happens only after selection and complete refit.
    print("Refit complete; now loading official validation images for one final evaluation...", flush=True)
    phase = perf_counter()
    validation = load_partition(root, manifest, split, "validation")
    if len(validation) != args.expected_validation:
        raise ValueError(f"Expected {args.expected_validation} validation rows, found {len(validation)}")
    if {r["source_id"] for r in training} & {r["source_id"] for r in validation}:
        raise ValueError("Source IDs overlap between training and validation")
    validation_features = load_features(validation, root, size=IMAGE_SIZE)
    validation_preprocessing_seconds = perf_counter() - phase
    mean_before, components_before = pipeline["pca"].mean_.copy(), pipeline["pca"].components_.copy()
    phase = perf_counter()
    predictions = pipeline.predict(validation_features)
    scores = pipeline.decision_function(validation_features)
    metrics = evaluate([int(r["label"]) for r in validation], predictions, scores, [r["category"] for r in validation])
    evaluation_seconds = perf_counter() - phase
    if not (np.array_equal(mean_before, pipeline["pca"].mean_) and np.array_equal(components_before, pipeline["pca"].components_)):
        raise RuntimeError("PCA changed during validation")

    config = {"image_size": IMAGE_SIZE, "seed": SEED, "components": selected["components"], "C": selected["C"],
        "kernel": "linear", "n_jobs": 1, "train_count": len(training), "validation_count": len(validation),
        "manifest_path": args.manifest.as_posix(), "split_path": args.split.as_posix(),
        "manifest_sha256": sha256(manifest), "split_sha256": sha256(split), "split_status": "official",
        "pca_grid": list(PCA_GRID), "C_grid": list(C_GRID), "cv_folds": CV_FOLDS,
        "cv_stratification": "original category", "cv_grouping": "source_id", "selection_metric": "mean CV balanced accuracy",
        "std_definition": "population standard deviation over five fold scores (ddof=0)",
        "runtime_definition": "per candidate wall time for five sequential fits and scoring; excludes shared pixel preprocessing",
        "preprocessing": PREPROCESSING_DESCRIPTION, "pca_solver": "randomized", "pca_whiten": False,
        "started_at_utc": started_at, "python": platform.python_version(),
        "dependencies": {name: version(name) for name in DEPENDENCIES}}
    save_model(model_path, pipeline, config)

    baseline_file = root / "results/baseline_linear_seed42/model.metrics.json"
    if baseline_file.exists():
        baseline = read_json(baseline_file)["metrics"]
        write_json(directory / "baseline_comparison.json",
                   {name: {"baseline": baseline[name], "selected": metrics[name], "delta": metrics[name] - baseline[name]}
                    for name in COMPARED})
    else:
        print("No baseline metrics found; skipping baseline_comparison.json", flush=True)
    verify_snapshot(root, before)
    verification = {"source_id_overlap": [], "folds": cv.fold_summaries(training, folds), "pca_fold_fit_audits": audits,
        "refit": refit_audit, "pca_unchanged_after_validation": True, "validation_evaluations": 1,
        "validation_loaded_only_after_selection_and_refit": True, "independent_test_set_accessed": False,
        "original_artifact_hashes_unchanged": before}
    runtime = {"training_preprocessing_seconds": preprocessing_seconds, "cv_seconds": cv_seconds,
        "refit_seconds": refit_seconds, "validation_preprocessing_seconds": validation_preprocessing_seconds,
        "validation_evaluation_seconds": evaluation_seconds, "total_wall_seconds": perf_counter() - start}
    write_run_files(directory / "model.joblib", config, metrics, runtime, verification,
                    prediction_rows(validation, predictions, scores))
    print(json.dumps({"selected": selected, "validation_metrics": metrics, "runtime": runtime}, indent=2), flush=True)


if __name__ == "__main__":
    main()
