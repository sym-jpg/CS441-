"""`smoke` / `train`: fit the PCA + SVM baseline on train, evaluate once on validation."""
import hashlib
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np
import sklearn

from ..config import DEPENDENCIES, IMAGE_SIZE, PREPROCESSING_DESCRIPTION, SEED
from ..data.io import sha256
from ..data.partition import load_partition, require_official_split
from ..evaluation.metrics import evaluate
from ..features.pixels import load_features
from ..models.pipeline import make_pipeline, save_model
from .common import prediction_rows, write_run_files

SMOKE_PER_CATEGORY = {"train": 8, "validation": 4}
SMOKE_COMPONENTS = 5


def run_baseline(root, manifest, split, model, smoke, components, kernel, c, gamma):
    """Returns (metrics, runtime). Raises SplitApprovalError when a full run is not approved."""
    started, started_at = perf_counter(), datetime.now(timezone.utc).isoformat()
    split_status = "smoke"
    if not smoke:
        split_status = require_official_split(manifest, split)["status"]
    print("Verifying image hashes and split integrity...", flush=True)
    phase = perf_counter()
    train = load_partition(root, manifest, split, "train")
    validation = load_partition(root, manifest, split, "validation")
    timings = {"integrity_checks_seconds": perf_counter() - phase}
    train_sources = {r["source_id"] for r in train if r.get("source_id")}
    validation_sources = {r["source_id"] for r in validation if r.get("source_id")}
    if train_sources & validation_sources:
        raise ValueError("Source IDs overlap between training and validation")
    if smoke:
        categories = ("real", "inpainting", "text2image")
        train = [r for cat in categories for r in [x for x in train if x["category"] == cat][:SMOKE_PER_CATEGORY["train"]]]
        validation = [r for cat in categories for r in [x for x in validation if x["category"] == cat][:SMOKE_PER_CATEGORY["validation"]]]
        model = root / "outputs/smoke/model.joblib"
        components = SMOKE_COMPONENTS
    if not 0 < components < min(len(train), IMAGE_SIZE * IMAGE_SIZE * 3):
        raise ValueError("PCA components must be positive and smaller than training sample/feature counts")
    pipeline = make_pipeline(components, kernel, c, gamma)
    print(f"Preprocessing {len(train)} training images...", flush=True)
    phase = perf_counter()
    training_features = load_features(train, root)
    timings["training_preprocessing_seconds"] = perf_counter() - phase
    print(f"Fitting PCA ({components} components) and {kernel} SVM...", flush=True)
    phase = perf_counter()
    pipeline.fit(training_features, [int(r["label"]) for r in train])
    timings["fit_seconds"] = perf_counter() - phase
    pca = pipeline["pca"]
    expected_mean = training_features.mean(axis=0)
    if pca.n_samples_ != len(train) or not np.allclose(pca.mean_, expected_mean, rtol=1e-5, atol=1e-7):
        raise ValueError("PCA training-only fit verification failed")
    mean_before, components_before = pca.mean_.copy(), pca.components_.copy()
    verification = {"source_id_overlap": sorted(train_sources & validation_sources),
        "train_source_count": len(train_sources), "validation_source_count": len(validation_sources),
        "all_images_hash_verified": True, "pca_fit_sample_count": int(pca.n_samples_),
        "pca_mean_matches_training_features": True,
        "pca_mean_max_absolute_error": float(np.max(np.abs(pca.mean_ - expected_mean))),
        "validation_hashes_verified_before_fit": True,
        "validation_features_extracted_after_fit": True,
        "training_features_sha256": hashlib.sha256(training_features.tobytes()).hexdigest(),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum())}
    del training_features
    print(f"Preprocessing and evaluating {len(validation)} validation images...", flush=True)
    phase = perf_counter()
    features = load_features(validation, root)
    timings["validation_preprocessing_seconds"] = perf_counter() - phase
    phase = perf_counter()
    predictions = pipeline.predict(features)
    scores = pipeline.decision_function(features)
    metrics = evaluate([int(r["label"]) for r in validation], predictions, scores,
                       [r["category"] for r in validation])
    timings["prediction_and_metrics_seconds"] = perf_counter() - phase
    verification["pca_unchanged_after_validation"] = bool(
        np.array_equal(pca.mean_, mean_before) and np.array_equal(pca.components_, components_before))
    if not verification["pca_unchanged_after_validation"]:
        raise ValueError("PCA changed during validation")
    metadata = {"smoke_test": smoke, "image_size": IMAGE_SIZE, "seed": SEED,
                "components": components, "kernel": kernel, "C": c, "gamma": gamma,
                "train_count": len(train), "validation_count": len(validation),
                "manifest_sha256": sha256(manifest), "split_sha256": sha256(split),
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "dependencies": {package: version(package) for package in DEPENDENCIES},
                "started_at_utc": started_at,
                "manifest_path": manifest.relative_to(root).as_posix(),
                "split_path": split.relative_to(root).as_posix(),
                "split_status": split_status,
                "pca_solver": "randomized", "pca_whiten": False,
                "positive_label": 1, "decision_threshold": 0.0,
                "preprocessing": PREPROCESSING_DESCRIPTION}
    phase = perf_counter()
    save_model(model, pipeline, metadata)
    timings["save_artifacts_seconds"] = perf_counter() - phase
    timings["total_wall_seconds"] = perf_counter() - started
    write_run_files(model, metadata, metrics, timings, verification, prediction_rows(validation, predictions, scores))
    print(f"Saved {model}")
    return metrics, timings

