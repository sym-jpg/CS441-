"""Nine fixed linear PCA/SVM configurations; training-only grouped CV, serial fits."""
import argparse
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import load_partition, sha256, write_csv
from .evaluation import evaluate
from .model import make_pipeline, save_model
from .preprocessing import load_features


def make_folds(rows):
    categories = np.array([r["category"] for r in rows])
    sources = np.array([r["source_id"] for r in rows])
    if any(not source for source in sources):
        raise ValueError("Source IDs are required")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(np.zeros(len(rows)), categories, sources))
    seen = []
    for training, heldout in folds:
        if set(sources[training]) & set(sources[heldout]):
            raise ValueError("CV source overlap")
        for field in ("sha256", "group_id"):
            left = {rows[i][field] for i in training if rows[i].get(field)}
            right = {rows[i][field] for i in heldout if rows[i].get(field)}
            if left & right:
                raise ValueError(f"CV {field} overlap")
        if set(categories[training]) != set(categories) or set(categories[heldout]) != set(categories):
            raise ValueError("CV fold missing an original category")
        seen.extend(heldout.tolist())
    if sorted(seen) != list(range(len(rows))):
        raise ValueError("Each training image must be held out exactly once")
    return folds


def best_configuration(results):
    # Deterministic first-in-grid tie break: ascending PCA, then ascending C.
    return max(results, key=lambda r: r["mean_cv_balanced_accuracy"])


def checked_fit(pipeline, features, labels):
    pipeline.fit(features, labels)
    pca = pipeline["pca"]
    expected_mean = features.mean(axis=0)
    if pca.n_samples_ != len(features) or not np.allclose(pca.mean_, expected_mean, rtol=1e-5, atol=1e-7):
        raise ValueError("PCA fit/sample-mean audit failed")
    return {"pca_fit_sample_count": int(pca.n_samples_), "pca_mean_matches_fit_features": True,
            "pca_mean_max_absolute_error": float(np.max(np.abs(pca.mean_ - expected_mean))),
            "fit_features_sha256": hashlib.sha256(features.tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/preliminary_linear_cv_seed42"))
    parser.add_argument("--model", type=Path, default=Path("outputs/preliminary_linear_cv_seed42/model.joblib"))
    args = parser.parse_args()
    root = Path.cwd().resolve()
    directory = root / args.output_dir
    model_path = root / args.model
    if directory.exists() or model_path.exists():
        raise FileExistsError("Experiment output already exists; refusing to overwrite")
    directory.mkdir(parents=True)
    start = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    manifest = root / "data/manifests/dataset.csv"
    split = root / "data/splits/official_seed42.csv"
    approval = json.loads(split.with_suffix(".json").read_text())
    assert approval["status"] == "official" and approval["provenance_confirmed"]
    assert sha256(manifest) == approval["manifest_sha256"] and sha256(split) == approval["split_sha256"]
    protected = [p for folder in ("results/baseline_linear_seed42", "outputs/baseline_linear_seed42", "data/manifests", "data/splits")
                 for p in (root / folder).rglob("*") if p.is_file()]
    before = {p.relative_to(root).as_posix(): sha256(p) for p in protected}
    print("Checking and preprocessing the 800 training images only...", flush=True)
    training = load_partition(root, manifest, split, "train")
    assert len(training) == 800
    phase = perf_counter()
    features = load_features(training, root, size=64)
    preprocessing_seconds = perf_counter() - phase
    labels = np.array([int(r["label"]) for r in training])
    categories = np.array([r["category"] for r in training])
    folds = make_folds(training)
    assignments = []
    fold_metadata = []
    for number, (fit, heldout) in enumerate(folds, 1):
        assignments.extend({"sample_id": training[i]["sample_id"], "source_id": training[i]["source_id"],
                            "category": training[i]["category"], "heldout_fold": number} for i in heldout)
        fold_metadata.append({"fold": number, "fit_count": len(fit), "heldout_count": len(heldout),
            "fit_categories": dict(Counter(categories[fit])), "heldout_categories": dict(Counter(categories[heldout])),
            "source_id_overlap": [], "duplicate_hash_overlap": [], "group_id_overlap": []})
    write_csv(directory / "cv_assignments.csv", assignments, ["sample_id", "source_id", "category", "heldout_fold"])
    results, fold_results, audits = [], [], []
    cv_start = perf_counter()
    # Exactly one fit at a time (n_jobs=1); no PCA reuse across folds or C values.
    for components in (50, 100, 200):
        for c in (0.1, 1.0, 10.0):
            candidate_start = perf_counter()
            candidate = []
            for number, (fit, heldout) in enumerate(folds, 1):
                fold_start = perf_counter()
                pipeline = make_pipeline(components, kernel="linear", c=c, seed=42)
                fit_features = features[fit]
                fit_start = perf_counter()
                audit = checked_fit(pipeline, fit_features, labels[fit])
                fit_seconds = perf_counter() - fit_start
                mean_before = pipeline["pca"].mean_.copy()
                components_before = pipeline["pca"].components_.copy()
                score_start = perf_counter()
                predicted = pipeline.predict(features[heldout])
                scores = pipeline.decision_function(features[heldout])
                metrics = evaluate(labels[heldout], predicted, scores, categories[heldout])
                assert np.array_equal(mean_before, pipeline["pca"].mean_)
                assert np.array_equal(components_before, pipeline["pca"].components_)
                row = {"components": components, "C": c, "fold": number,
                       "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
                       "f1": metrics["f1"], "fit_seconds": fit_seconds,
                       "score_seconds": perf_counter() - score_start, "total_seconds": perf_counter() - fold_start}
                candidate.append(row); fold_results.append(row)
                audits.append({"components": components, "C": c, "fold": number, **audit,
                               "pca_unchanged_after_heldout_scoring": True})
                print(f"PCA={components} C={c:g} fold={number}/5 balanced_accuracy={metrics['balanced_accuracy']:.4f}", flush=True)
            result = {"components": components, "C": c, "kernel": "linear"}
            for metric in ("accuracy", "balanced_accuracy", "f1"):
                values = [r[metric] for r in candidate]
                result[f"mean_cv_{metric}"] = float(np.mean(values))
                result[f"std_cv_{metric}"] = float(np.std(values, ddof=0))
            result.update(runtime_seconds=perf_counter() - candidate_start,
                          mean_fit_seconds=float(np.mean([r["fit_seconds"] for r in candidate])),
                          std_fit_seconds=float(np.std([r["fit_seconds"] for r in candidate], ddof=0)))
            results.append(result)
            write_csv(directory / "cv_results.csv", results, list(results[0]))
            write_csv(directory / "cv_fold_results.csv", fold_results, list(fold_results[0]))
    cv_seconds = perf_counter() - cv_start
    selected = best_configuration(results)
    print("Selected solely from CV: " + json.dumps(selected), flush=True)
    (directory / "selection.json").write_text(json.dumps({"criterion": "mean_cv_balanced_accuracy",
        "tie_break": "first in ascending PCA then C grid", "selected": selected,
        "validation_images_loaded_at_selection": False}, indent=2) + "\n")
    phase = perf_counter()
    pipeline = make_pipeline(selected["components"], kernel="linear", c=selected["C"], seed=42)
    refit_audit = checked_fit(pipeline, features, labels)
    refit_seconds = perf_counter() - phase
    del features
    # First validation image access happens only after selection and complete refit.
    print("Refit complete; now loading official validation images for one final evaluation...", flush=True)
    phase = perf_counter()
    validation = load_partition(root, manifest, split, "validation")
    assert len(validation) == 200
    source_overlap = {r["source_id"] for r in training} & {r["source_id"] for r in validation}
    assert not source_overlap
    validation_features = load_features(validation, root, size=64)
    validation_preprocessing_seconds = perf_counter() - phase
    mean_before, components_before = pipeline["pca"].mean_.copy(), pipeline["pca"].components_.copy()
    phase = perf_counter()
    predictions = pipeline.predict(validation_features)
    scores = pipeline.decision_function(validation_features)
    metrics = evaluate([int(r["label"]) for r in validation], predictions, scores, [r["category"] for r in validation])
    evaluation_seconds = perf_counter() - phase
    assert np.array_equal(mean_before, pipeline["pca"].mean_)
    assert np.array_equal(components_before, pipeline["pca"].components_)
    config = {"image_size": 64, "seed": 42, "components": selected["components"], "C": selected["C"],
        "kernel": "linear", "n_jobs": 1, "train_count": 800, "validation_count": 200,
        "manifest_path": "data/manifests/dataset.csv", "split_path": "data/splits/official_seed42.csv",
        "manifest_sha256": sha256(manifest), "split_sha256": sha256(split), "split_status": "official",
        "pca_grid": [50, 100, 200], "C_grid": [0.1, 1, 10], "cv_folds": 5,
        "cv_stratification": "original category", "cv_grouping": "source_id", "selection_metric": "mean CV balanced accuracy",
        "std_definition": "population standard deviation over five fold scores (ddof=0)",
        "runtime_definition": "per candidate wall time for five sequential fits and scoring; excludes shared pixel preprocessing",
        "preprocessing": "EXIF orientation; alpha on white; RGB; stretch 64x64 Lanczos; float32 /255",
        "pca_solver": "randomized", "pca_whiten": False, "started_at_utc": started_at,
        "python": platform.python_version(), "dependencies": {name: version(name) for name in ("numpy", "Pillow", "scikit-learn", "scipy", "joblib")}}
    save_model(model_path, pipeline, config)
    write_csv(directory / "model.predictions.csv", [{"sample_id": r["sample_id"], "path": r["path"],
        "source_id": r["source_id"], "category": r["category"], "label": r["label"],
        "prediction": int(p), "score": float(s)} for r, p, s in zip(validation, predictions, scores)],
        ["sample_id", "path", "source_id", "category", "label", "prediction", "score"])
    baseline = json.loads((root / "results/baseline_linear_seed42/model.metrics.json").read_text())["metrics"]
    comparison = {name: {"baseline": baseline[name], "selected": metrics[name], "delta": metrics[name] - baseline[name]}
                  for name in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "human_fpr")}
    assert all(sha256(root / path) == digest for path, digest in before.items())
    verification = {"source_id_overlap": [], "folds": fold_metadata, "pca_fold_fit_audits": audits,
        "refit": refit_audit, "pca_unchanged_after_validation": True, "validation_evaluations": 1,
        "validation_loaded_only_after_selection_and_refit": True, "independent_test_set_accessed": False,
        "original_artifact_hashes_unchanged": before}
    runtime = {"training_preprocessing_seconds": preprocessing_seconds, "cv_seconds": cv_seconds,
        "refit_seconds": refit_seconds, "validation_preprocessing_seconds": validation_preprocessing_seconds,
        "validation_evaluation_seconds": evaluation_seconds, "total_wall_seconds": perf_counter() - start}
    for filename, content in {"model.config.json": config, "model.runtime.json": runtime,
        "model.verification.json": verification, "baseline_comparison.json": comparison,
        "model.metrics.json": {"metadata": config, "metrics": metrics, "runtime": runtime}}.items():
        (directory / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "validation_metrics": metrics, "runtime": runtime}, indent=2), flush=True)


if __name__ == "__main__":
    main()
