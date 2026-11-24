"""Training-only, fixed-fold pixel/RBF and frozen ResNet50/SVM comparisons.

The five CV folds are reloaded from the archived linear-CV run so every family is scored on identical splits.
Validation and test images are never opened.
Run: python -m artwork_classifier.experiments.compare_features --extractor-python /path/to/torch/python
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import CV_FOLDS, DEFAULT_MANIFEST, DEFAULT_OFFICIAL_SPLIT, EXPECTED_TRAIN
from ..data.io import read_csv, read_json, sha256, write_csv, write_json
from ..data.partition import load_partition, require_official_split
from ..features.pixels import load_features
from ..models.pipeline import family_pipeline
from . import cv
from .common import category_arrays, cross_validate, mean_std, refuse_overwrite, snapshot_hashes, verify_snapshot
from .embeddings import ensure_embedding_cache, load_embeddings

METRICS = ("accuracy", "balanced_accuracy", "f1", "roc_auc", "human_fpr", "precision", "recall")
C_GRID = (0.1, 1.0, 10.0)
GAMMA_GRID = ("scale", 0.001, 0.01)
ARCHIVE = Path("results/experiment_archive/linear_cv_seed42")
BASELINE_OUTPUTS = "outputs/baseline_linear_seed42"
RESNET_TRAIN_CACHE = Path("data/cache/resnet50_train")


def validate_pixel_baseline_reference(actual, reference):
    """The re-run pixel baseline must reproduce the archived CV numbers (sanity check of the fixed folds)."""
    for metric in ("accuracy", "balanced_accuracy", "f1"):
        if not np.isclose(actual["mean_" + metric], float(reference["mean_cv_" + metric]), rtol=0, atol=0.005):
            raise ValueError(f"Pixel baseline CV {metric} differs from the archived reference")


def run_family(out, family, features, grid, folds, labels, categories, rows, state):
    """CV one family over its grid; append to the shared result tables; keep the best by balanced accuracy."""
    best_score, best_run = -1, None
    for c, gamma in grid:
        run = cross_validate(lambda: family_pipeline(family, c, gamma), features, labels, categories, folds)
        for fold in run.folds:
            state["fold_scores"].append({"family": family, "C": c, "gamma": str(gamma), "fold": fold["fold"],
                **{name: fold["metrics"][name] for name in METRICS}, "runtime_seconds": fold["total_seconds"]})
            state["audit_rows"].append({"family": family, "C": c, "gamma": str(gamma), "fold": fold["fold"],
                "fit_count": fold["fit_count"], "heldout_count": fold["heldout_count"], "source_overlap": 0,
                "fit_mean_matches": fold["audit"]["transform_mean_matches_fit_features"],
                "transform_unchanged_during_scoring": fold["audit"]["transform_unchanged_during_scoring"]})
        summary = {"family": family, "C": c, "gamma": str(gamma)}
        for metric in METRICS:
            summary["mean_" + metric], summary["std_" + metric] = mean_std([f["metrics"][metric] for f in run.folds])
        summary["runtime_seconds"] = sum(f["total_seconds"] for f in run.folds)
        state["results"].append(summary)
        write_csv(out / "cv_results.csv", state["results"], list(state["results"][0]))
        write_csv(out / "cv_fold_scores.csv", state["fold_scores"], list(state["fold_scores"][0]))
        if summary["mean_balanced_accuracy"] > best_score:
            best_score, best_run = summary["mean_balanced_accuracy"], run
            state["winners"][family] = summary
        print(json.dumps(summary), flush=True)
    write_csv(out / (family + "_selected_oof.csv"), [{"sample_id": row["sample_id"], "source_id": row["source_id"],
        "category": row["category"], "label": row["label"], "prediction": int(p), "score": float(s)}
        for row, p, s in zip(rows, best_run.predictions, best_run.scores)],
        ["sample_id", "source_id", "category", "label", "prediction", "score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractor-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/rbf_resnet_cv_seed42"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", type=Path, default=DEFAULT_OFFICIAL_SPLIT)
    parser.add_argument("--expected-train", type=int, default=EXPECTED_TRAIN)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    out = root / args.output_dir
    refuse_overwrite(out)
    out.mkdir(parents=True)
    start = perf_counter()
    manifest, split = root / args.manifest, root / args.split
    require_official_split(manifest, split)
    # Protect shared/baseline artifacts without opening validation/test images.
    protected = snapshot_hashes(root, directories=[BASELINE_OUTPUTS], git_tracked=True)

    rows = load_partition(root, manifest, split, "train")
    if len(rows) != args.expected_train:
        raise ValueError(f"Expected {args.expected_train} training rows, found {len(rows)}")
    archive = root / ARCHIVE
    if sha256(archive / "cv_assignments.csv") != read_json(archive / "summary.json")["fold_assignments_sha256"]:
        raise ValueError("Archived fold checksum mismatch")
    folds = cv.load_folds(rows, read_csv(archive / "cv_assignments.csv"))
    labels, categories = category_arrays(rows)
    config = {"seed": 42, "n_jobs": 1, "train_count": len(rows), "folds": CV_FOLDS,
        "fold_assignments": (archive / "cv_assignments.csv").relative_to(root).as_posix(),
        "fold_assignments_sha256": sha256(archive / "cv_assignments.csv"),
        "manifest_sha256": sha256(manifest), "official_split_sha256": sha256(split),
        "pixel_preprocessing": "Unchanged original image_features: 64x64 RGB, EXIF, white alpha, /255",
        "pixel_scaling": "No new scaler; same pixel normalization and PCA settings as original baseline",
        "resnet_scaling": "StandardScaler fit separately on each fold's fit part; no PCA",
        "C_grid": list(C_GRID), "gamma_grid": list(GAMMA_GRID),
        "validation_accessed": False, "test_accessed": False,
        "selection": "Mean CV balanced accuracy; deterministic grid-order tie break",
        "std_definition": "Population SD over five folds (ddof=0)",
        "runtime_definition": "Five serial fits/scoring per candidate; feature extraction reported separately"}
    write_json(out / "config.json", config)
    state = {"results": [], "fold_scores": [], "audit_rows": [], "winners": {}}

    def run(family, features, grid):
        run_family(out, family, features, grid, folds, labels, categories, rows, state)

    phase = perf_counter()
    print(f"Preprocessing only {len(rows)} training images into original 64x64 pixel features...", flush=True)
    pixels = load_features(rows, root)
    pixel_preprocessing_seconds = perf_counter() - phase
    run("pixel_baseline", pixels, [(1.0, "scale")])
    reference = next(r for r in read_csv(archive / "cv_results.csv") if int(r["components"]) == 100 and float(r["C"]) == 1)
    validate_pixel_baseline_reference(state["winners"]["pixel_baseline"], reference)
    rbf_grid = [(c, gamma) for c in C_GRID for gamma in GAMMA_GRID]
    run("pixel_rbf", pixels, rbf_grid)
    del pixels

    cache, _, extraction = ensure_embedding_cache(root, root / RESNET_TRAIN_CACHE, rows, manifest, args.extractor_python)
    embeddings = load_embeddings(cache, len(rows))
    run("resnet_linear", embeddings, [(c, "scale") for c in C_GRID])
    run("resnet_rbf", embeddings, rbf_grid)

    verify_snapshot(root, protected)
    verification = {"validation_images_accessed": 0, "test_images_accessed": 0,
        "cv_assignments_reused_exactly": True, "cv_fits": len(state["audit_rows"]), "fold_audits": state["audit_rows"],
        "original_artifact_hashes_unchanged": protected, "embedding_cache_sha256": sha256(cache)}
    for name, content in {"selection.json": state["winners"], "verification.json": verification,
        "feature_extraction.json": extraction,
        "runtime.json": {"pixel_preprocessing_seconds": pixel_preprocessing_seconds,
            "resnet_extraction_seconds": extraction["extraction_seconds"], "total_wall_seconds": perf_counter() - start}}.items():
        write_json(out / name, content)
    print("TRAINING-ONLY COMPARISON COMPLETE " + json.dumps(state["winners"]), flush=True)


if __name__ == "__main__":
    main()
