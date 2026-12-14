import argparse
import json
import platform
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter
from collections import Counter
from pathlib import Path

import sklearn
import numpy as np

from .dataset import FIELDS, build_manifest, load_partition, sha256, split_rows, write_csv
from .evaluation import evaluate
from .model import make_pipeline, predict_image, save_model
from .preprocessing import load_features


def main():
    started = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description="CPU PCA + SVM baseline")
    parser.add_argument("command", choices=["prepare", "smoke", "train", "predict"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/dataset.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/provisional_seed42.csv"))
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--components", type=int, default=100)
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--model", type=Path, default=Path("outputs/pca_svm.joblib"))
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.gamma not in {"scale", "auto"}:
        try:
            args.gamma = float(args.gamma)
        except ValueError:
            parser.error("gamma must be scale, auto, or a positive number")
        if args.gamma <= 0:
            parser.error("gamma must be positive")
    root = args.root.resolve()
    manifest, split, model = (root / p for p in (args.manifest, args.split, args.model))
    if args.command == "prepare":
        provenance = root / args.provenance if args.provenance else root / "data/manifests/provenance.csv"
        if args.provenance and not provenance.exists():
            parser.error(f"Provenance file not found: {provenance}")
        rows = build_manifest(root, provenance if provenance.exists() else None)
        assignments, method = split_rows(rows)
        write_csv(manifest, rows, FIELDS)
        write_csv(split, assignments, ["sample_id", "split", "leakage_group"])
        metadata = {"status": "provisional", "provenance_confirmed": False, "seed": 42,
                    "method": method, "manifest_sha256": sha256(manifest),
                    "split_sha256": sha256(split),
                    "counts": dict(Counter(a["split"] + "/" + r["category"] for r, a in zip(rows, assignments)))}
        split.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2))
        return
    if args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        print(json.dumps(predict_image(model, root / args.image), indent=2))
        return
    if args.command == "train":
        meta_path = split.with_suffix(".json")
        if not meta_path.exists():
            parser.error("Full training requires official split metadata")
        meta = json.loads(meta_path.read_text())
        if meta.get("status") != "official" or meta.get("provenance_confirmed") is not True:
            parser.error("Full training is blocked until provenance and official split are confirmed")
        if meta.get("manifest_sha256") != sha256(manifest) or meta.get("split_sha256") != sha256(split):
            parser.error("Official split/manifest checksum mismatch")
    print("Verifying image hashes and split integrity...", flush=True)
    phase = perf_counter()
    train = load_partition(root, manifest, split, "train")
    validation = load_partition(root, manifest, split, "validation")
    timings = {"integrity_checks_seconds": perf_counter() - phase}
    train_sources = {r["source_id"] for r in train if r.get("source_id")}
    validation_sources = {r["source_id"] for r in validation if r.get("source_id")}
    if train_sources & validation_sources:
        raise ValueError("Source IDs overlap between training and validation")
    smoke = args.command == "smoke"
    if smoke:
        train = [r for cat in ("real", "inpainting", "text2image") for r in [x for x in train if x["category"] == cat][:8]]
        validation = [r for cat in ("real", "inpainting", "text2image") for r in [x for x in validation if x["category"] == cat][:4]]
        model = root / "outputs/smoke/model.joblib"
    components = 5 if smoke else args.components
    if not 0 < components < min(len(train), 64 * 64 * 3):
        parser.error("PCA components must be positive and smaller than training sample/feature counts")
    pipeline = make_pipeline(components, args.kernel, args.c, args.gamma)
    print(f"Preprocessing {len(train)} training images...", flush=True)
    phase = perf_counter()
    training_features = load_features(train, root)
    timings["training_preprocessing_seconds"] = perf_counter() - phase
    print(f"Fitting PCA ({components} components) and {args.kernel} SVM...", flush=True)
    phase = perf_counter()
    pipeline.fit(training_features, [int(r["label"]) for r in train])
    timings["fit_seconds"] = perf_counter() - phase
    pca = pipeline["pca"]
    expected_mean = training_features.mean(axis=0)
    if pca.n_samples_ != len(train) or not np.allclose(pca.mean_, expected_mean, rtol=1e-5, atol=1e-7):
        raise ValueError("PCA training-only fit verification failed")
    mean_before = pca.mean_.copy()
    components_before = pca.components_.copy()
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
    metadata = {"smoke_test": smoke, "image_size": 64, "seed": 42,
                "components": components, "kernel": args.kernel, "C": args.c, "gamma": args.gamma,
                "train_count": len(train), "validation_count": len(validation),
                "manifest_sha256": sha256(manifest), "split_sha256": sha256(split),
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "dependencies": {package: version(package) for package in ("numpy", "Pillow", "scikit-learn", "scipy", "joblib")},
                "started_at_utc": started_at,
                "manifest_path": manifest.relative_to(root).as_posix(),
                "split_path": split.relative_to(root).as_posix(),
                "split_status": meta["status"] if not smoke else "smoke",
                "pca_solver": "randomized", "pca_whiten": False,
                "positive_label": 1, "decision_threshold": 0.0,
                "preprocessing": "EXIF orientation; alpha on white; RGB; stretch 64x64 Lanczos; float32 /255"}
    phase = perf_counter()
    save_model(model, pipeline, metadata)
    write_csv(model.with_suffix(".predictions.csv"), [dict(sample_id=r["sample_id"], label=r["label"],
              path=r["path"], category=r["category"], source_id=r["source_id"],
              prediction=int(p), score=float(s)) for r, p, s in zip(validation, predictions, scores)],
              ["sample_id", "path", "label", "category", "source_id", "prediction", "score"])
    model.with_suffix(".config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    model.with_suffix(".verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    timings["save_artifacts_seconds"] = perf_counter() - phase
    timings["total_wall_seconds"] = perf_counter() - started
    model.with_suffix(".runtime.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    model.with_suffix(".metrics.json").write_text(json.dumps({"metadata": metadata, "metrics": metrics,
                "runtime": timings, "verification": verification}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(json.dumps(timings, indent=2))
    print(f"Saved {model}")


if __name__ == "__main__":
    main()
