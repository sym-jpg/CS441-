"""Refit two fixed CV-selected models, then evaluate each once on official validation."""
import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from .compare_features import feature_pipeline
from .dataset import load_partition, sha256, write_csv
from .evaluation import evaluate
from .model import save_model
from .preprocessing import load_features


def transform_state(transform):
    return {key: getattr(transform, key).copy() for key in ("mean_", "components_", "scale_", "var_") if hasattr(transform, key)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractor-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/selected_rbf_validation_seed42"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/selected_rbf_validation_seed42"))
    parser.add_argument("--cv-results", type=Path, default=Path("results/rbf_resnet_cv_seed42"))
    args = parser.parse_args()
    root = Path.cwd().resolve()
    out = root / args.output_dir
    models = root / args.model_dir
    cv_directory = root / args.cv_results
    if out.exists() or any(models.glob("*/model.joblib")):
        raise FileExistsError("Refusing to overwrite a completed evaluation")
    out.mkdir(parents=True)
    start = perf_counter()
    manifest, split = root / "data/manifests/dataset.csv", root / "data/splits/official_seed42.csv"
    approval = json.loads(split.with_suffix(".json").read_text())
    if approval["status"] != "official" or not approval["provenance_confirmed"]:
        raise ValueError("Official split approval required")
    assert sha256(manifest) == approval["manifest_sha256"] and sha256(split) == approval["split_sha256"]
    selection = json.loads((cv_directory / "selection.json").read_text())
    assert selection["pixel_rbf"]["C"] == 1 and selection["pixel_rbf"]["gamma"] == "0.001"
    assert selection["resnet_rbf"]["C"] == 1 and selection["resnet_rbf"]["gamma"] == "scale"
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    protected = {path: sha256(root / path) for path in tracked}
    for directory in ("outputs/baseline_linear_seed42", "results/rbf_resnet_cv_seed42", "data/cache/resnet50_train"):
        for path in (root / directory).rglob("*"):
            if path.is_file():
                protected[path.relative_to(root).as_posix()] = sha256(path)
    checkpoint = root / "data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
    protected[checkpoint.relative_to(root).as_posix()] = sha256(checkpoint)
    phase = perf_counter()
    training = load_partition(root, manifest, split, "train")
    assert len(training) == 800
    train_checks_seconds = perf_counter() - phase
    train_cache = root / "data/cache/resnet50_train/features.npy"
    train_index = root / "data/cache/resnet50_train/index.json"
    train_meta = json.loads(train_cache.with_suffix(".json").read_text())
    assert json.loads(train_index.read_text())["rows"] == training
    assert train_meta["index_sha256"] == sha256(train_index)
    assert train_meta["checkpoint_sha256"] == sha256(checkpoint)
    cv_verification = json.loads((cv_directory / "verification.json").read_text())
    assert cv_verification["embedding_cache_sha256"] == sha256(train_cache)
    embeddings = np.load(train_cache, mmap_mode="r")
    assert embeddings.shape == (800, 2048) and embeddings.dtype == np.float32
    labels = [int(r["label"]) for r in training]
    phase = perf_counter()
    print("Preprocessing 800 training images for pixel PCA50/RBF...", flush=True)
    pixels = load_features(training, root)
    pixel_preprocessing_seconds = perf_counter() - phase
    pipelines, audits, fit_times, states = {}, {}, {}, {}
    for family, features, gamma in (("pixel_rbf", pixels, 0.001), ("resnet_rbf", embeddings, "scale")):
        phase = perf_counter()
        pipeline = feature_pipeline(family, c=1, gamma=gamma)
        pipeline.fit(features, labels)
        fit_times[family] = perf_counter() - phase
        transform = pipeline[0]
        expected = features.mean(axis=0, dtype=None if family == "pixel_rbf" else np.float64)
        count = transform.n_samples_ if family == "pixel_rbf" else int(transform.n_samples_seen_)
        assert count == 800 and np.allclose(transform.mean_, expected, rtol=1e-5, atol=1e-7)
        assert pipeline["svm"].fit_status_ == 0
        audits[family] = {"fit_count": 800, "transform_mean_matches_training_features": True,
            "mean_max_absolute_error": float(np.abs(transform.mean_ - expected).max()),
            "resolved_gamma": float(pipeline["svm"]._gamma), "fit_status": int(pipeline["svm"].fit_status_)}
        states[family] = transform_state(transform)
        pipelines[family] = pipeline
        print(f"Refit complete: {family}, {fit_times[family]:.3f} seconds", flush=True)
    del pixels
    # Both fixed models have been refitted before any validation image is loaded.
    phase = perf_counter()
    validation = load_partition(root, manifest, split, "validation")
    assert len(validation) == 200
    validation_checks_seconds = perf_counter() - phase
    overlaps = {key: sorted({r[key] for r in training} & {r[key] for r in validation}) for key in ("source_id", "group_id", "sha256")}
    assert not any(overlaps.values())
    validation_ids = {r["sample_id"] for r in validation}
    assert not validation_ids & {r["sample_id"] for r in training}
    cache_dir = root / "data/cache/resnet50_validation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    validation_index = cache_dir / "index.json"
    validation_index_data = json.dumps({"manifest_sha256": sha256(manifest), "partition": "validation", "rows": validation}, indent=2) + "\n"
    if validation_index.exists() and validation_index.read_text() != validation_index_data:
        raise ValueError("Existing validation cache index differs")
    validation_index.write_text(validation_index_data, encoding="utf-8")
    validation_cache = cache_dir / "features.npy"
    phase = perf_counter()
    if not validation_cache.exists():
        subprocess.run([str(args.extractor_python), str(root / "artwork_classifier/extract_resnet.py"),
            "--root", str(root), "--index", str(validation_index), "--cache", str(validation_cache),
            "--checkpoint", str(checkpoint), "--expected-count", "200"], check=True)
    extraction_wall_seconds = perf_counter() - phase
    validation_meta = json.loads(validation_cache.with_suffix(".json").read_text())
    assert validation_meta["index_sha256"] == sha256(validation_index)
    for key in ("weights", "checkpoint_sha256", "preprocessing", "torch", "torchvision", "Pillow", "dtype", "frozen", "batch_norm_eval"):
        assert validation_meta[key] == train_meta[key], f"Training/validation extractor changed: {key}"
    validation_embeddings = np.load(validation_cache, mmap_mode="r")
    assert validation_embeddings.shape == (200, 2048) and validation_embeddings.dtype == np.float32
    assert np.isfinite(validation_embeddings).all()
    phase = perf_counter()
    validation_pixels = load_features(validation, root)
    pixel_validation_preprocessing_seconds = perf_counter() - phase
    all_metrics = {}
    for family, features, gamma in (("pixel_rbf", validation_pixels, 0.001), ("resnet_rbf", validation_embeddings, "scale")):
        pipeline = pipelines[family]
        phase = perf_counter()
        predictions = pipeline.predict(features)
        scores = pipeline.decision_function(features)
        metrics = evaluate([int(r["label"]) for r in validation], predictions, scores, [r["category"] for r in validation])
        evaluation_seconds = perf_counter() - phase
        assert all(np.array_equal(value, getattr(pipeline[0], key)) for key, value in states[family].items())
        audits[family].update(validation_evaluations=1, transform_unchanged_after_validation=True,
            both_models_fitted_before_loading_validation=True, source_overlap=overlaps,
            all_partition_image_hashes_verified=True, independent_test_set_accessed=False)
        directory = out / family
        directory.mkdir()
        config = {"family": family, "seed": 42, "n_jobs": 1, "kernel": "rbf", "C": 1, "gamma": gamma,
            "components": 50 if family == "pixel_rbf" else None, "image_size": 64 if family == "pixel_rbf" else 224,
            "representation": "normalized RGB pixels" if family == "pixel_rbf" else "frozen ImageNet ResNet50 2048D",
            "scaling": "none beyond original /255 pixels" if family == "pixel_rbf" else "StandardScaler fitted on 800 training embeddings",
            "train_count": 800, "validation_count": 200, "manifest_path": "data/manifests/dataset.csv",
            "split_path": "data/splits/official_seed42.csv", "manifest_sha256": sha256(manifest), "split_sha256": sha256(split),
            "split_status": "official", "selection_source": (cv_directory / "selection.json").relative_to(root).as_posix(),
            "selection_sha256": sha256(cv_directory / "selection.json"),
            "selection": "Fixed parameters specified by user; no new tuning",
            "preprocessing": "Original EXIF/white alpha/RGB/64x64 Lanczos/float32 /255" if family == "pixel_rbf" else train_meta,
            "inference_input": "12288 pixel features" if family == "pixel_rbf" else "2048 raw ResNet50 embeddings; scaler included in saved pipeline"}
        runtime = {"fit_seconds": fit_times[family], "evaluation_seconds": evaluation_seconds,
            "training_pixel_preprocessing_seconds": pixel_preprocessing_seconds if family == "pixel_rbf" else 0,
            "training_embedding_cache_reused": family == "resnet_rbf",
            "validation_feature_preparation_seconds": pixel_validation_preprocessing_seconds if family == "pixel_rbf" else extraction_wall_seconds}
        save_model(models / family / "model.joblib", pipeline, config)
        write_csv(directory / "model.predictions.csv", [{"sample_id": r["sample_id"], "path": r["path"], "source_id": r["source_id"],
            "category": r["category"], "label": r["label"], "prediction": int(p), "score": float(s)} for r, p, s in zip(validation, predictions, scores)],
            ["sample_id", "path", "source_id", "category", "label", "prediction", "score"])
        for name, data in {"model.config.json": config, "model.runtime.json": runtime, "model.verification.json": audits[family],
            "model.metrics.json": {"metadata": config, "metrics": metrics, "runtime": runtime, "verification": audits[family]}}.items():
            (directory / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        all_metrics[family] = metrics
        print(f"VALIDATION {family}: " + json.dumps(metrics), flush=True)
    assert all(sha256(root / path) == value for path, value in protected.items())
    verification = {"original_artifact_hashes_unchanged": protected, "source_overlap": overlaps,
        "validation_evaluations_per_model": 1, "test_images_accessed": 0,
        "refits": audits, "train_embedding_cache_sha256": sha256(train_cache),
        "validation_embedding_cache_sha256": sha256(validation_cache), "pretrained_weights_reused": True,
        "train_extraction": train_meta, "validation_extraction": validation_meta}
    runtime = {"train_integrity_checks_seconds": train_checks_seconds, "validation_integrity_checks_seconds": validation_checks_seconds,
        "pixel_training_preprocessing_seconds": pixel_preprocessing_seconds, "pixel_validation_preprocessing_seconds": pixel_validation_preprocessing_seconds,
        "validation_embedding_extraction_process_seconds": extraction_wall_seconds,
        "fit_seconds": fit_times, "total_wall_seconds": perf_counter() - start}
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(json.dumps({"metrics": all_metrics, "runtime": runtime}, indent=2), flush=True)


if __name__ == "__main__":
    main()
