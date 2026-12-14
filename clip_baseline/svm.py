"""Fit a weighted linear SVM on a fine-tuned CLIP image encoder."""
import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.svm import SVC

from artwork_classifier_refactor.artwork_classifier.data.io import sha256, write_csv, write_json

from .__main__ import CLASSES, PROJECT
from .audit import validation_audit
from .finetune import ClipClassifier, load_backbone, prepare_data, resolve_device, restore_checkpoint
from .images import IMAGE_CONFIG, JPEG_HISTORY, TRAIN_VIEWS, VALIDATION_VIEWS, ImageEncoder, extract

SVM_C = 1.0
SVM_THRESHOLD = 0.0
MODEL_VERSION = 1


def load_last_block(path):
    with path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        checkpoint.seek(0)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("mode") != "last-block":
        raise ValueError("Expected a last-block fine-tuning checkpoint")
    return payload, digest


def make_encoder(payload, cache_dir, device):
    visual, transform = load_backbone(cache_dir)
    model = ClipClassifier(visual, "last-block")
    restore_checkpoint(model, payload)
    return ImageEncoder(model.visual, transform, device)


def fit_svm(features, rows, weights):
    labels = np.array([int(row["label"]) for row in rows])
    head = SVC(kernel="linear", C=SVM_C)
    head.fit(
        np.concatenate([features[view] for view in TRAIN_VIEWS]),
        np.tile(labels, len(TRAIN_VIEWS)),
        sample_weight=np.tile(weights / len(TRAIN_VIEWS), len(TRAIN_VIEWS)),
    )
    return head


def save_run(output, head, report, rows, scores):
    records = []
    for index, row in enumerate(rows):
        record = {key: row[key] for key in ("sample_id", "source_id", "category", "label", "format")}
        for view, values in scores.items():
            score = float(values[index])
            record[f"{view}_decision_score"] = score
            record[f"{view}_prediction"] = int(score >= SVM_THRESHOLD)
        records.append(record)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)
        joblib.dump({"version": MODEL_VERSION, "head": head, "run": report["run"]}, staging / "model.joblib")
        write_json(staging / "metrics.json", report)
        write_csv(staging / "predictions.csv", records, list(records[0]))
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}")
        staging.rename(output)


def train(args):
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    payload, checkpoint_sha256 = load_last_block(args.checkpoint)
    checkpoint_config = payload["config"]
    manifest_sha256 = sha256(args.manifest)
    split_sha256 = sha256(args.split)
    if (checkpoint_config.get("manifest_sha256") != manifest_sha256
            or checkpoint_config.get("split_sha256") != split_sha256):
        raise ValueError("Fine-tuning checkpoint does not match the requested manifest and split")
    if payload.get("epoch") != checkpoint_config.get("epochs") or payload.get("epoch", 0) < 1:
        raise ValueError("Expected the checkpoint from the final fine-tuning epoch")

    device = resolve_device(args.device)
    rows, validation, annotations, train_paths, val_paths, weights, report = prepare_data(args)
    encoder = make_encoder(payload, args.cache_dir, device)
    started = perf_counter()
    print(f"Extracting four training views for {len(rows)} images on {device}", file=sys.stderr, flush=True)
    train_features = extract(encoder, train_paths, TRAIN_VIEWS, args.batch_size)
    extracted = perf_counter()
    head = fit_svm(train_features, rows, weights)
    fitted = perf_counter()
    print(f"Scoring five validation views for {len(validation)} images", file=sys.stderr, flush=True)
    val_features = extract(encoder, val_paths, VALIDATION_VIEWS, args.batch_size)
    scores = {view: head.decision_function(values) for view, values in val_features.items()}
    report.update(
        validation=validation_audit(validation, scores, annotations, threshold=SVM_THRESHOLD),
        run={
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_epoch": payload["epoch"],
            "checkpoint_seed": checkpoint_config["seed"],
            "checkpoint_device": checkpoint_config.get("device_used"),
            "image_config": IMAGE_CONFIG,
            "jpeg_history": JPEG_HISTORY,
            "manifest_sha256": manifest_sha256,
            "split_sha256": split_sha256,
            "content_labels_sha256": sha256(args.content_labels) if args.content_labels else None,
            "training_views": list(TRAIN_VIEWS),
            "training_embeddings": len(rows) * len(TRAIN_VIEWS),
            "classifier": {
                "type": "SVC",
                "kernel": "linear",
                "C": SVM_C,
                "threshold": SVM_THRESHOLD,
                "score": "decision_function",
                "support_vectors_by_class": head.n_support_.tolist(),
            },
            "device": str(device),
            "batch_size": args.batch_size,
            "versions": {
                package: version(package)
                for package in ("numpy", "Pillow", "scikit-learn", "torch", "torchvision", "clip")
            },
        },
        runtime={
            "training_extraction_seconds": extracted - started,
            "svm_fit_seconds": fitted - extracted,
            "validation_seconds": perf_counter() - fitted,
        },
    )
    save_run(args.output, head, report, validation, scores)
    print(json.dumps(report["validation"]["canonical"], indent=2))


def load_svm(model_path, checkpoint_path, cache_dir, device):
    """Load a trusted SVM bundle and reconstruct its exact CLIP encoder."""
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or bundle.get("version") != MODEL_VERSION:
        raise ValueError(f"Unsupported CLIP SVM bundle: {model_path}")
    payload, checkpoint_sha256 = load_last_block(checkpoint_path)
    if checkpoint_sha256 != bundle["run"]["checkpoint_sha256"]:
        raise ValueError("Fine-tuning checkpoint does not match this SVM model")
    return bundle["head"], make_encoder(payload, cache_dir, resolve_device(device))


def predict(args):
    head, encoder = load_svm(args.model, args.checkpoint, args.cache_dir, args.device)
    embeddings = extract(encoder, [args.image], ("canonical",), batch_size=1)["canonical"]
    score = float(head.decision_function(embeddings)[0])
    label = int(score >= SVM_THRESHOLD)
    print(json.dumps({"label": label, "class": CLASSES[label], "decision_score": score}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="fit the SVM and evaluate official validation")
    inference = commands.add_parser("predict", help="score a single image using the saved SVM")
    for command in (training, inference):
        command.add_argument("--checkpoint", type=Path, required=True, help="last.pt from last-block fine-tuning")
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--cache-dir", type=Path, default=PROJECT / "data/cache/clip")
    training.add_argument("--root", type=Path, default=PROJECT)
    training.add_argument("--manifest", type=Path, default=PROJECT / "data/manifests/dataset.csv")
    training.add_argument("--split", type=Path, default=PROJECT / "data/splits/official_seed42.csv")
    training.add_argument("--content-labels", type=Path)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--output", type=Path, default=PROJECT / "outputs/clip_last_block_svm_seed42")
    inference.add_argument("--model", type=Path, required=True, help="trusted SVM model.joblib")
    inference.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.batch_size < 1:
                raise ValueError("--batch-size must be positive")
            train(args)
        else:
            predict(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
