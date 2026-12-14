"""Helpers shared by every experiment script.

Everything that used to be copy-pasted between tune_linear / compare_features /
refit_selected_rbf / __main__ lives here: overwrite guard, protected-artifact hashing,
fit audits, the CV loop and the standard result files.
"""
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import CATEGORIES, PREDICTION_FIELDS
from ..data.io import sha256, write_csv, write_json
from ..evaluation.metrics import evaluate

TRANSFORM_STATE_KEYS = ("mean_", "components_", "scale_", "var_")


# ----------------------------------------------------------------- guards
def refuse_overwrite(*paths):
    for path in paths:
        if Path(path).exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment output: {path}")


def snapshot_hashes(root, directories=(), files=(), git_tracked=False):
    """sha256 of every protected file, keyed by posix path relative to root."""
    root = Path(root)
    paths = []
    if git_tracked:
        listing = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().rstrip("\0")
        paths += [p for p in listing.split("\0") if p]
    for directory in directories:
        paths += [p.relative_to(root).as_posix() for p in (root / directory).rglob("*") if p.is_file()]
    for file in files:
        paths.append(Path(file).as_posix() if not Path(file).is_absolute() else Path(file).relative_to(root).as_posix())
    return {path: sha256(root / path) for path in dict.fromkeys(paths)}


def verify_snapshot(root, before):
    changed = [path for path, digest in before.items() if sha256(Path(root) / path) != digest]
    if changed:
        raise RuntimeError(f"Protected artifacts changed during the experiment: {changed}")


# ------------------------------------------------------------ fit auditing
def transform_state(step):
    return {key: getattr(step, key).copy() for key in TRANSFORM_STATE_KEYS if hasattr(step, key)}


def assert_state_unchanged(step, state):
    if not all(np.array_equal(value, getattr(step, key)) for key, value in state.items()):
        raise RuntimeError("Feature transform changed after fitting (it must only be fitted on training data)")


def fit_with_audit(pipeline, features, labels, hash_features=False):
    """Fit and prove the first step (PCA / StandardScaler) saw exactly these rows.

    Returns an audit dict. Raises if the fitted mean differs from the training-feature mean.
    """
    pipeline.fit(features, labels)
    step = pipeline[0]
    is_scaler = hasattr(step, "n_samples_seen_")
    count = int(step.n_samples_seen_) if is_scaler else int(step.n_samples_)
    expected = np.asarray(features).mean(axis=0, dtype=np.float64 if is_scaler else None)
    if count != len(features) or not np.allclose(step.mean_, expected, rtol=1e-5, atol=1e-7):
        raise ValueError("Transform fit/sample-mean audit failed")
    audit = {"fit_sample_count": count, "transform_mean_matches_fit_features": True,
             "transform_mean_max_absolute_error": float(np.max(np.abs(step.mean_ - expected)))}
    if hash_features:
        audit["fit_features_sha256"] = hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()
    return audit


# ------------------------------------------------------------- CV loop
@dataclass
class CVResult:
    folds: list           # one dict per fold: fold, metrics, audit, timings, counts
    predictions: np.ndarray
    scores: np.ndarray


def cross_validate(build, features, labels, categories, folds, hash_features=False, announce=None):
    """Fit a fresh pipeline per fold (serial), score the held-out part, keep out-of-fold output.

    `build()` returns an unfitted pipeline whose first step is a PCA or StandardScaler.
    """
    out = []
    predictions = np.empty(len(labels), dtype=np.int64)
    margins = np.empty(len(labels), dtype=np.float64)
    for number, (fit, heldout) in enumerate(folds, 1):
        started = perf_counter()
        pipeline = build()
        fit_features = features[fit]
        phase = perf_counter()
        audit = fit_with_audit(pipeline, fit_features, labels[fit], hash_features)
        fit_seconds = perf_counter() - phase
        state = transform_state(pipeline[0])
        phase = perf_counter()
        predicted = pipeline.predict(features[heldout])
        scores = pipeline.decision_function(features[heldout])
        metrics = evaluate(labels[heldout], predicted, scores, categories[heldout])
        assert_state_unchanged(pipeline[0], state)
        score_seconds = perf_counter() - phase
        predictions[heldout], margins[heldout] = predicted, scores
        out.append({"fold": number, "metrics": metrics, "audit": {**audit, "transform_unchanged_during_scoring": True},
                    "fit_count": len(fit), "heldout_count": len(heldout),
                    "fit_seconds": fit_seconds, "score_seconds": score_seconds,
                    "total_seconds": perf_counter() - started})
        if announce:
            announce(number, metrics)
    return CVResult(out, predictions, margins)


def mean_std(values):
    """Mean and population SD (ddof=0) over fold scores."""
    return float(np.mean(values)), float(np.std(values, ddof=0))


# ----------------------------------------------------------- result files
def sidecar(base: Path, kind: str) -> Path:
    """model.joblib + 'metrics.json' -> model.metrics.json (same naming as the original scripts)."""
    base = Path(base)
    return base.parent / f"{base.stem}.{kind}"


def prediction_rows(rows, predictions, scores):
    return [{"sample_id": r["sample_id"], "path": r["path"], "source_id": r["source_id"],
             "category": r["category"], "label": r["label"], "prediction": int(p), "score": float(s)}
            for r, p, s in zip(rows, predictions, scores)]


def write_run_files(base, config, metrics, runtime, verification=None, predictions=None):
    """Write <stem>.{config,runtime,verification,metrics}.json and <stem>.predictions.csv."""
    if predictions is not None:
        write_csv(sidecar(base, "predictions.csv"), predictions, PREDICTION_FIELDS)
    write_json(sidecar(base, "config.json"), config)
    if verification is not None:
        write_json(sidecar(base, "verification.json"), verification)
    write_json(sidecar(base, "runtime.json"), runtime)
    document = {"metadata": config, "metrics": metrics, "runtime": runtime}
    if verification is not None:
        document["verification"] = verification
    write_json(sidecar(base, "metrics.json"), document)


def category_arrays(rows):
    labels = np.array([int(r["label"]) for r in rows])
    categories = np.array([r["category"] for r in rows])
    assert all(CATEGORIES[c] == l for c, l in zip(categories, labels))
    return labels, categories
