import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from artwork_classifier_refactor.artwork_classifier.data.io import read_json, sha256, write_csv, write_json
from artwork_classifier_refactor.artwork_classifier.data.partition import load_partition, require_official_split

from .audit import THRESHOLD, aspect, dataset_audit, read_content, training_weights, validation_audit
from .images import IMAGE_CONFIG, JPEG_HISTORY, TRAIN_VIEWS, VALIDATION_VIEWS, ClipEncoder, extract

PROJECT = Path(__file__).resolve().parents[1]
CLASSES = {0: "human", 1: "ai"}
CLASSIFIER_C = 1.0
MODEL_VERSION = 1


def load_data(args):
    require_official_split(args.manifest, args.split)
    train, validation = [load_partition(args.root, args.manifest, args.split, partition, verify_hashes=False)
                         for partition in ("train", "validation")]
    annotations = None
    if args.content_labels is not None:
        annotations = read_content(args.content_labels, {row["sample_id"] for row in train + validation})
    return train, validation, annotations


def image_paths(root, rows):
    paths = [root / row["path"] for row in rows]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} original images under {root}. First missing: {missing[0]}")
    return paths


def verify_images(rows, paths):
    for row, path in zip(rows, paths):
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {path}")


def fit_head(features, rows, weights):
    values = np.concatenate([features[view] for view in TRAIN_VIEWS])
    labels = np.tile([int(row["label"]) for row in rows], len(TRAIN_VIEWS))
    sample_weights = np.tile(weights / len(TRAIN_VIEWS), len(TRAIN_VIEWS))
    head = LogisticRegression(C=CLASSIFIER_C, solver="lbfgs", max_iter=1000)
    head.fit(values, labels, sample_weight=sample_weights)
    return {
        "version": MODEL_VERSION,
        "image_config": IMAGE_CONFIG,
        "classifier": {"type": "logistic_regression", "C": CLASSIFIER_C, "threshold": THRESHOLD},
        "coefficients": head.coef_[0].tolist(),
        "intercept": float(head.intercept_[0]),
    }


def ai_scores(model, embeddings):
    return expit(embeddings @ np.asarray(model["coefficients"]) + model["intercept"])


def save_run(output, model, report, validation, scores, annotations):
    records = []
    for i, row in enumerate(validation):
        framing, background = (annotations or {}).get(row["sample_id"], ("", ""))
        record = {field: row[field] for field in ("sample_id", "source_id", "category", "label", "format")}
        record.update(aspect=aspect(row), framing=framing, background=background)
        for view, values in scores.items():
            record[f"{view}_ai_score"] = float(values[i])
            record[f"{view}_prediction"] = int(values[i] >= THRESHOLD)
        records.append(record)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)
        write_json(staging / "model.json", model)
        write_json(staging / "metrics.json", report)
        write_csv(staging / "predictions.csv", records, list(records[0]))
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}")
        staging.rename(output)


def train_run(args, train, validation, annotations, weights, report):
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    all_paths = image_paths(args.root, train + validation)
    train_paths, val_paths = all_paths[:len(train)], all_paths[len(train):]
    verify_images(train, train_paths)
    encoder = ClipEncoder(args.device, args.cache_dir)
    print(f"Extracting CLIP embeddings for {len(train)} training images on {encoder.device}", file=sys.stderr)
    model = fit_head(extract(encoder, train_paths, TRAIN_VIEWS, args.batch_size), train, weights)
    verify_images(validation, val_paths)
    print(f"Scoring {len(validation)} validation images", file=sys.stderr)
    val_features = extract(encoder, val_paths, VALIDATION_VIEWS, args.batch_size)
    scores = {view: ai_scores(model, features) for view, features in val_features.items()}
    report.update({
        "validation": validation_audit(validation, scores, annotations),
        "run": {
            "manifest_sha256": sha256(args.manifest),
            "split_sha256": sha256(args.split),
            "content_labels_sha256": sha256(args.content_labels) if args.content_labels else None,
            "training_views": TRAIN_VIEWS,
            "jpeg_history": JPEG_HISTORY,
            "device": str(encoder.device),
            "versions": {name: version(name) for name in ("numpy", "Pillow", "scikit-learn", "torch", "torchvision")},
        },
    })
    save_run(args.output, model, report, validation, scores, annotations)
    print(json.dumps(report["validation"]["canonical"], indent=2))


def predict(args):
    model = read_json(args.model)
    if model.get("version") != MODEL_VERSION or model.get("image_config") != IMAGE_CONFIG:
        raise ValueError("Model version or image preprocessing does not match this baseline")
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")
    encoder = ClipEncoder(args.device, args.cache_dir)
    features = extract(encoder, [args.image], ("canonical",), batch_size=1)["canonical"]
    score = float(ai_scores(model, features)[0])
    label = int(score >= model["classifier"]["threshold"])
    print(json.dumps({"label": label, "class": CLASSES[label], "ai_score": score}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Frozen CLIP + binary logistic regression for anime artworks")
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit", help="audit format and content imbalance using manifest metadata")
    train_parser = commands.add_parser("train", help="fit on the official training split and score official validation")
    predict_parser = commands.add_parser("predict", help="score a single JPEG or PNG using the saved head")
    for command in (audit_parser, train_parser):
        command.add_argument("--root", type=Path, default=PROJECT, help="base path for manifest image paths")
        command.add_argument("--manifest", type=Path, default=PROJECT / "data/manifests/dataset.csv")
        command.add_argument("--split", type=Path, default=PROJECT / "data/splits/official_seed42.csv")
        command.add_argument("--content-labels", type=Path, help="CSV of sample_id, framing and background")
    for command in (train_parser, predict_parser):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--cache-dir", type=Path, default=PROJECT / "data/cache/clip")
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--output", type=Path, default=PROJECT / "outputs/clip_baseline_full")
    predict_parser.add_argument("--model", type=Path, required=True)
    predict_parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.command == "predict":
            predict(args)
            return
        if args.command == "train" and args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        train, validation, annotations = load_data(args)
        weights, balance = training_weights(train, annotations)
        report = {"dataset": dataset_audit(train, validation, annotations), "training_balance": balance}
        if args.command == "audit":
            print(json.dumps(report, indent=2))
        else:
            train_run(args, train, validation, annotations, weights, report)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
