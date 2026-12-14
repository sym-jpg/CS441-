"""Training-only, fixed-fold pixel/RBF and frozen ResNet50/SVM comparisons."""
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .dataset import load_partition, read_csv, sha256, write_csv
from .evaluation import evaluate
from .preprocessing import load_features

METRICS = ("accuracy", "balanced_accuracy", "f1", "roc_auc", "human_fpr", "precision", "recall")


def validate_pixel_baseline_reference(actual, reference):
    for metric in ("accuracy", "balanced_accuracy", "f1"):
        if not np.isclose(actual["mean_" + metric], float(reference["mean_cv_" + metric]),
                          rtol=0, atol=0.005):
            raise ValueError(f"Pixel baseline CV {metric} differs from the archived reference")


def preserved_folds(rows, assignments):
    lookup = {row["sample_id"]: row for row in assignments}
    if len(lookup) != len(assignments) or set(lookup) != {r["sample_id"] for r in rows}:
        raise ValueError("Archived folds must cover exactly the approved training records")
    fold_numbers = np.array([int(lookup[row["sample_id"]]["heldout_fold"]) for row in rows])
    if set(fold_numbers) != set(range(1, 6)):
        raise ValueError("Expected the five archived folds")
    for row in rows:
        if lookup[row["sample_id"]]["source_id"] != row["source_id"]:
            raise ValueError("Source IDs changed")
    folds = []
    for number in range(1, 6):
        fit, heldout = np.flatnonzero(fold_numbers != number), np.flatnonzero(fold_numbers == number)
        if len(fit) != 640 or len(heldout) != 160:
            raise ValueError("Unexpected archived fold size")
        for key in ("source_id", "group_id", "sha256"):
            if {rows[i][key] for i in fit} & {rows[i][key] for i in heldout}:
                raise ValueError(f"Cross-fold leakage: {key}")
        folds.append((fit, heldout))
    return folds


def feature_pipeline(family, c, gamma="scale"):
    steps = []
    if family.startswith("pixel"):
        components = 100 if family == "pixel_baseline" else 50
        steps.append(("pca", PCA(n_components=components, svd_solver="randomized", random_state=42)))
    else:
        steps.append(("scaler", StandardScaler()))
    kernel = "linear" if family in ("pixel_baseline", "resnet_linear") else "rbf"
    steps.append(("svm", SVC(kernel=kernel, C=c, gamma=gamma, random_state=42)))
    return Pipeline(steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractor-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/rbf_resnet_cv_seed42"))
    args = parser.parse_args()
    root = Path.cwd().resolve()
    out = root / args.output_dir
    if out.exists():
        raise FileExistsError("Refusing to overwrite experiment results")
    out.mkdir(parents=True)
    start = perf_counter()
    manifest, split = root / "data/manifests/dataset.csv", root / "data/splits/official_seed42.csv"
    approval = json.loads(split.with_suffix(".json").read_text())
    if approval["status"] != "official" or sha256(manifest) != approval["manifest_sha256"] or sha256(split) != approval["split_sha256"]:
        raise ValueError("Approved split/manifest check failed")
    # Protect original shared/baseline artifacts without opening validation/test images.
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    baseline_outputs = [p.relative_to(root).as_posix() for p in (root / "outputs/baseline_linear_seed42").rglob("*") if p.is_file()]
    protected = {path: sha256(root / path) for path in tracked + baseline_outputs}
    rows = load_partition(root, manifest, split, "train")
    if len(rows) != 800:
        raise ValueError("Expected 800 training rows")
    archive = root / "results/experiment_archive/linear_cv_seed42"
    archive_meta = json.loads((archive / "summary.json").read_text())
    if sha256(archive / "cv_assignments.csv") != archive_meta["fold_assignments_sha256"]:
        raise ValueError("Archived fold checksum mismatch")
    folds = preserved_folds(rows, read_csv(archive / "cv_assignments.csv"))
    labels = np.array([int(row["label"]) for row in rows])
    categories = np.array([row["category"] for row in rows])
    config = {"seed": 42, "n_jobs": 1, "train_count": 800, "folds": 5,
        "fold_assignments": (archive / "cv_assignments.csv").relative_to(root).as_posix(),
        "fold_assignments_sha256": sha256(archive / "cv_assignments.csv"),
        "manifest_sha256": sha256(manifest), "official_split_sha256": sha256(split),
        "pixel_preprocessing": "Unchanged original image_features: 64x64 RGB, EXIF, white alpha, /255",
        "pixel_scaling": "No new scaler; same pixel normalization and PCA settings as original baseline",
        "resnet_scaling": "StandardScaler fit separately on each 640-image fold; no PCA",
        "C_grid": [0.1, 1, 10], "gamma_grid": ["scale", 0.001, 0.01],
        "validation_accessed": False, "test_accessed": False,
        "selection": "Mean CV balanced accuracy; deterministic grid-order tie break",
        "std_definition": "Population SD over five folds (ddof=0)",
        "runtime_definition": "Five serial fits/scoring per candidate; feature extraction reported separately"}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    all_results, fold_scores, audit_rows, winners = [], [], [], {}

    def run_family(family, features, grid):
        best_score = -1
        best_predictions = None
        for c, gamma in grid:
            phase = perf_counter()
            current = []
            oof = np.empty(800, dtype=np.int64)
            margins = np.empty(800, dtype=np.float64)
            for number, (fit, heldout) in enumerate(folds, 1):
                fold_start = perf_counter()
                pipeline = feature_pipeline(family, c, gamma)
                x_fit = features[fit]
                pipeline.fit(x_fit, labels[fit])
                transform = pipeline[0]
                if family.startswith("pixel"):
                    assert transform.n_samples_ == 640
                else:
                    assert int(transform.n_samples_seen_) == 640
                expected_mean = x_fit.mean(axis=0, dtype=np.float64 if not family.startswith("pixel") else None)
                assert np.allclose(transform.mean_, expected_mean, rtol=1e-5, atol=1e-7)
                state = {key: getattr(transform, key).copy() for key in ("mean_", "components_", "scale_", "var_") if hasattr(transform, key)}
                predicted = pipeline.predict(features[heldout])
                scores = pipeline.decision_function(features[heldout])
                metrics = evaluate(labels[heldout], predicted, scores, categories[heldout])
                assert all(np.array_equal(value, getattr(transform, key)) for key, value in state.items())
                record = {"family": family, "C": c, "gamma": str(gamma), "fold": number,
                          **{name: metrics[name] for name in METRICS}, "runtime_seconds": perf_counter() - fold_start}
                fold_scores.append(record); current.append(record)
                oof[heldout] = predicted; margins[heldout] = scores
                audit_rows.append({"family": family, "C": c, "gamma": str(gamma), "fold": number,
                    "fit_count": 640, "heldout_count": 160, "source_overlap": 0,
                    "fit_mean_matches": True, "transform_unchanged_during_scoring": True})
            summary = {"family": family, "C": c, "gamma": str(gamma)}
            for metric in METRICS:
                summary["mean_" + metric] = float(np.mean([r[metric] for r in current]))
                summary["std_" + metric] = float(np.std([r[metric] for r in current], ddof=0))
            summary["runtime_seconds"] = perf_counter() - phase
            all_results.append(summary)
            write_csv(out / "cv_results.csv", all_results, list(all_results[0]))
            write_csv(out / "cv_fold_scores.csv", fold_scores, list(fold_scores[0]))
            if summary["mean_balanced_accuracy"] > best_score:
                best_score = summary["mean_balanced_accuracy"]
                winners[family] = summary
                best_predictions = (oof, margins)
            print(json.dumps(summary), flush=True)
        predictions, scores = best_predictions
        write_csv(out / (family + "_selected_oof.csv"), [{"sample_id": row["sample_id"],
            "source_id": row["source_id"], "category": row["category"], "label": row["label"],
            "prediction": int(prediction), "score": float(score)} for row, prediction, score in zip(rows, predictions, scores)],
            ["sample_id", "source_id", "category", "label", "prediction", "score"])

    phase = perf_counter()
    print("Preprocessing only 800 training images into original 64x64 pixel features...", flush=True)
    pixels = load_features(rows, root)
    pixel_preprocessing_seconds = perf_counter() - phase
    run_family("pixel_baseline", pixels, [(1.0, "scale")])
    reference = next(r for r in read_csv(archive / "cv_results.csv") if int(r["components"]) == 100 and float(r["C"]) == 1)
    validate_pixel_baseline_reference(winners["pixel_baseline"], reference)
    run_family("pixel_rbf", pixels, [(c, gamma) for c in (0.1, 1.0, 10.0) for gamma in ("scale", 0.001, 0.01)])
    del pixels
    cache_dir = root / "data/cache/resnet50_train"
    cache_dir.mkdir(parents=True, exist_ok=True)
    index = cache_dir / "index.json"
    index_data = json.dumps({"manifest_sha256": sha256(manifest), "rows": rows}, indent=2) + "\n"
    if index.exists() and index.read_text() != index_data:
        raise ValueError("ResNet cache index differs")
    index.write_text(index_data, encoding="utf-8")
    cache = cache_dir / "features.npy"
    checkpoint = root / "data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
    if not cache.exists():
        subprocess.run([str(args.extractor_python), str(root / "artwork_classifier/extract_resnet.py"),
            "--root", str(root), "--index", str(index), "--cache", str(cache), "--checkpoint", str(checkpoint)], check=True)
    extraction = json.loads(cache.with_suffix(".json").read_text())
    if extraction["index_sha256"] != sha256(index) or not extraction["frozen"] or not extraction["batch_norm_eval"]:
        raise ValueError("Feature cache provenance check failed")
    embeddings = np.load(cache, mmap_mode="r")
    if embeddings.shape != (800, 2048) or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError("Unexpected embedding cache")
    run_family("resnet_linear", embeddings, [(c, "scale") for c in (0.1, 1.0, 10.0)])
    run_family("resnet_rbf", embeddings, [(c, gamma) for c in (0.1, 1.0, 10.0) for gamma in ("scale", 0.001, 0.01)])
    assert all(sha256(root / path) == value for path, value in protected.items())
    verification = {"validation_images_accessed": 0, "test_images_accessed": 0,
        "cv_assignments_reused_exactly": True, "cv_fits": len(audit_rows), "fold_audits": audit_rows,
        "original_artifact_hashes_unchanged": protected, "embedding_cache_sha256": sha256(cache)}
    for name, content in {"selection.json": winners, "verification.json": verification,
        "feature_extraction.json": extraction, "runtime.json": {"pixel_preprocessing_seconds": pixel_preprocessing_seconds,
            "resnet_extraction_seconds": extraction["extraction_seconds"], "total_wall_seconds": perf_counter() - start}}.items():
        (out / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print("TRAINING-ONLY COMPARISON COMPLETE " + json.dumps(winners), flush=True)


if __name__ == "__main__":
    main()
