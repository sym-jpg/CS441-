"""Refit the CV-selected pixel-RBF and ResNet-RBF models, then evaluate each once on official validation.

Hyper-parameters are read from the CV run's selection.json; nothing is tuned here.
Both models are fitted before any validation image is opened.
Run: python -m artwork_classifier.experiments.refit_selected --extractor-python /path/to/torch/python
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import DEFAULT_MANIFEST, DEFAULT_OFFICIAL_SPLIT, EXPECTED_TRAIN, EXPECTED_VALIDATION
from ..data.io import read_json, sha256, write_json
from ..data.partition import load_partition, require_official_split
from ..evaluation.metrics import evaluate
from ..features.pixels import load_features
from ..models.pipeline import family_pipeline, save_model
from ..cli import parse_gamma
from .common import (assert_state_unchanged, fit_with_audit, prediction_rows, refuse_overwrite,
                     snapshot_hashes, transform_state, verify_snapshot, write_run_files)
from .embeddings import CHECKPOINT, EXTRACTOR_KEYS, ensure_embedding_cache, load_embeddings

FAMILIES = ("pixel_rbf", "resnet_rbf")
PROTECTED_DIRECTORIES = ("outputs/baseline_linear_seed42", "results/rbf_resnet_cv_seed42", "data/cache/resnet50_train")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractor-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/selected_rbf_validation_seed42"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/selected_rbf_validation_seed42"))
    parser.add_argument("--cv-results", type=Path, default=Path("results/rbf_resnet_cv_seed42"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", type=Path, default=DEFAULT_OFFICIAL_SPLIT)
    parser.add_argument("--expected-train", type=int, default=EXPECTED_TRAIN)
    parser.add_argument("--expected-validation", type=int, default=EXPECTED_VALIDATION)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    out, models, cv_directory = root / args.output_dir, root / args.model_dir, root / args.cv_results
    refuse_overwrite(out, *models.glob("*/model.joblib"))
    out.mkdir(parents=True)
    start = perf_counter()
    manifest, split = root / args.manifest, root / args.split
    require_official_split(manifest, split)
    selection = read_json(cv_directory / "selection.json")
    params = {family: (float(selection[family]["C"]), parse_gamma(selection[family]["gamma"])) for family in FAMILIES}
    print("Refitting CV-selected parameters: " + json.dumps({f: list(v) for f, v in params.items()}), flush=True)

    checkpoint = root / CHECKPOINT
    protected = snapshot_hashes(root, directories=PROTECTED_DIRECTORIES, files=[CHECKPOINT], git_tracked=True)

    # ---- training side: integrity, cached embeddings, pixel features
    phase = perf_counter()
    training = load_partition(root, manifest, split, "train")
    if len(training) != args.expected_train:
        raise ValueError(f"Expected {args.expected_train} training rows, found {len(training)}")
    train_checks_seconds = perf_counter() - phase
    train_cache = root / "data/cache/resnet50_train/features.npy"
    train_index = root / "data/cache/resnet50_train/index.json"
    train_meta = read_json(train_cache.with_suffix(".json"))
    if read_json(train_index)["rows"] != training:
        raise ValueError("Training embedding index differs from the approved training rows")
    if train_meta["index_sha256"] != sha256(train_index) or train_meta["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Training embedding cache provenance mismatch")
    if read_json(cv_directory / "verification.json")["embedding_cache_sha256"] != sha256(train_cache):
        raise ValueError("Training embedding cache changed since the CV run")
    embeddings = load_embeddings(train_cache, len(training))
    labels = [int(r["label"]) for r in training]
    phase = perf_counter()
    print(f"Preprocessing {len(training)} training images for pixel features...", flush=True)
    pixels = load_features(training, root)
    pixel_preprocessing_seconds = perf_counter() - phase

    # ---- fit both models on all training data
    pipelines, audits, fit_times, states = {}, {}, {}, {}
    for family, features in (("pixel_rbf", pixels), ("resnet_rbf", embeddings)):
        c, gamma = params[family]
        phase = perf_counter()
        pipeline = family_pipeline(family, c=c, gamma=gamma)
        audit = fit_with_audit(pipeline, features, labels)
        fit_times[family] = perf_counter() - phase
        if pipeline["svm"].fit_status_ != 0:
            raise RuntimeError(f"SVM fit failed for {family}")
        audits[family] = {**audit, "resolved_gamma": float(pipeline["svm"]._gamma), "fit_status": int(pipeline["svm"].fit_status_)}
        states[family] = transform_state(pipeline[0])
        pipelines[family] = pipeline
        print(f"Refit complete: {family}, {fit_times[family]:.3f} seconds", flush=True)
    del pixels

    # ---- validation side: opened only now, after both fits
    phase = perf_counter()
    validation = load_partition(root, manifest, split, "validation")
    if len(validation) != args.expected_validation:
        raise ValueError(f"Expected {args.expected_validation} validation rows, found {len(validation)}")
    validation_checks_seconds = perf_counter() - phase
    overlaps = {key: sorted({r[key] for r in training} & {r[key] for r in validation}) for key in ("source_id", "group_id", "sha256")}
    if any(overlaps.values()) or {r["sample_id"] for r in validation} & {r["sample_id"] for r in training}:
        raise ValueError("Training/validation overlap")
    phase = perf_counter()
    validation_cache, _, validation_meta = ensure_embedding_cache(
        root, root / "data/cache/resnet50_validation", validation, manifest, args.extractor_python,
        extra_index_fields={"partition": "validation"})
    extraction_wall_seconds = perf_counter() - phase
    for key in EXTRACTOR_KEYS:
        if validation_meta[key] != train_meta[key]:
            raise ValueError(f"Training/validation extractor changed: {key}")
    validation_embeddings = load_embeddings(validation_cache, len(validation))
    phase = perf_counter()
    validation_pixels = load_features(validation, root)
    pixel_validation_preprocessing_seconds = perf_counter() - phase

    all_metrics = {}
    for family, features in (("pixel_rbf", validation_pixels), ("resnet_rbf", validation_embeddings)):
        pipeline, (c, gamma) = pipelines[family], params[family]
        phase = perf_counter()
        predictions = pipeline.predict(features)
        scores = pipeline.decision_function(features)
        metrics = evaluate([int(r["label"]) for r in validation], predictions, scores, [r["category"] for r in validation])
        evaluation_seconds = perf_counter() - phase
        assert_state_unchanged(pipeline[0], states[family])
        audits[family].update(validation_evaluations=1, transform_unchanged_after_validation=True,
            both_models_fitted_before_loading_validation=True, source_overlap=overlaps,
            all_partition_image_hashes_verified=True, independent_test_set_accessed=False)
        is_pixel = family == "pixel_rbf"
        config = {"family": family, "seed": 42, "n_jobs": 1, "kernel": "rbf", "C": c, "gamma": gamma,
            "components": 50 if is_pixel else None, "image_size": 64 if is_pixel else 224,
            "representation": "normalized RGB pixels" if is_pixel else "frozen ImageNet ResNet50 2048D",
            "scaling": "none beyond original /255 pixels" if is_pixel else f"StandardScaler fitted on {len(training)} training embeddings",
            "train_count": len(training), "validation_count": len(validation),
            "manifest_path": args.manifest.as_posix(), "split_path": args.split.as_posix(),
            "manifest_sha256": sha256(manifest), "split_sha256": sha256(split), "split_status": "official",
            "selection_source": (cv_directory / "selection.json").relative_to(root).as_posix(),
            "selection_sha256": sha256(cv_directory / "selection.json"),
            "selection": "Parameters read from the CV selection.json; no new tuning",
            "preprocessing": "Original EXIF/white alpha/RGB/64x64 Lanczos/float32 /255" if is_pixel else train_meta,
            "inference_input": "12288 pixel features" if is_pixel else "2048 raw ResNet50 embeddings; scaler included in saved pipeline"}
        runtime = {"fit_seconds": fit_times[family], "evaluation_seconds": evaluation_seconds,
            "training_pixel_preprocessing_seconds": pixel_preprocessing_seconds if is_pixel else 0,
            "training_embedding_cache_reused": not is_pixel,
            "validation_feature_preparation_seconds": pixel_validation_preprocessing_seconds if is_pixel else extraction_wall_seconds}
        save_model(models / family / "model.joblib", pipeline, config)
        write_run_files(out / family / "model.joblib", config, metrics, runtime, audits[family],
                        prediction_rows(validation, predictions, scores))
        all_metrics[family] = metrics
        print(f"VALIDATION {family}: " + json.dumps(metrics), flush=True)

    verify_snapshot(root, protected)
    verification = {"original_artifact_hashes_unchanged": protected, "source_overlap": overlaps,
        "validation_evaluations_per_model": 1, "test_images_accessed": 0, "refits": audits,
        "train_embedding_cache_sha256": sha256(train_cache), "validation_embedding_cache_sha256": sha256(validation_cache),
        "pretrained_weights_reused": True, "train_extraction": train_meta, "validation_extraction": validation_meta}
    runtime = {"train_integrity_checks_seconds": train_checks_seconds, "validation_integrity_checks_seconds": validation_checks_seconds,
        "pixel_training_preprocessing_seconds": pixel_preprocessing_seconds,
        "pixel_validation_preprocessing_seconds": pixel_validation_preprocessing_seconds,
        "validation_embedding_extraction_process_seconds": extraction_wall_seconds,
        "fit_seconds": fit_times, "total_wall_seconds": perf_counter() - start}
    write_json(out / "verification.json", verification)
    write_json(out / "runtime.json", runtime)
    print(json.dumps({"metrics": all_metrics, "runtime": runtime}, indent=2), flush=True)


if __name__ == "__main__":
    main()
