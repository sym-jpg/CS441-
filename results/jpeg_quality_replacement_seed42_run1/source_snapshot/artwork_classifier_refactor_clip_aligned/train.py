"""Train the legacy pixel/ResNet model families on CLIP-aligned image views."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from clip_baseline.images import VALIDATION_VIEWS, image_views
from artwork_classifier_refactor.artwork_classifier.data.partition import (
    load_partition, require_official_split)
from artwork_classifier_refactor.artwork_classifier.evaluation.metrics import evaluate
from artwork_classifier_refactor.artwork_classifier.models.pipeline import family_pipeline


DEFAULT_FAMILIES = {
    "pixel_baseline": {"C": 1.0, "gamma": "scale"},
    "pixel_rbf": {"C": 1.0, "gamma": 0.001},
    "resnet_linear": {"C": 0.1, "gamma": "scale"},
    "resnet_rbf": {"C": 1.0, "gamma": "scale"},
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def pixel_features(images, size):
    return np.stack([
        np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
        .reshape(-1) / 255.0 for image in images
    ])


def collect_views(rows, root, views, family, batch_size, device, resnet_cache, jpeg_quality=90):
    paths = [root / row["path"] for row in rows]
    for row, path in zip(rows, paths):
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {path}")

    output = {}
    if family.startswith("pixel"):
        for view in views:
            chunks = []
            for start in range(0, len(paths), batch_size):
                images = [image_views(path, (view,), jpeg_quality=jpeg_quality)[view]
                          for path in paths[start:start + batch_size]]
                chunks.append(pixel_features(images, 64))
            output[view] = np.concatenate(chunks)
        return output, {"representation": "pixels", "image_size": 64}

    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    torch.manual_seed(42)
    torch.set_num_threads(min(4, __import__("os").cpu_count() or 1))
    weights = ResNet50_Weights.IMAGENET1K_V2
    torch.hub.set_dir(str(resnet_cache))
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False).eval().to(device)
    transform = weights.transforms()
    output = {}
    with torch.inference_mode():
        for view in views:
            chunks = []
            for start in range(0, len(paths), batch_size):
                images = [image_views(path, (view,), jpeg_quality=jpeg_quality)[view]
                          for path in paths[start:start + batch_size]]
                tensors = torch.stack([transform(image) for image in images]).to(device)
                chunks.append(model(tensors).float().cpu().numpy())
            output[view] = np.concatenate(chunks)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "resnet50-11ad3fa6.pth"
    return output, {
        "representation": "frozen ImageNet ResNet50 2048D",
        "image_size": 224,
        "weights": "ResNet50_Weights.IMAGENET1K_V2",
        "weights_sha256": digest(checkpoint) if checkpoint.is_file() else None,
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "device": str(device),
        "preprocessing": str(transform),
    }


def train_one(family, params, features, train_rows):
    train_x = features["canonical"]
    labels = np.asarray([int(row["label"]) for row in train_rows])
    pipeline = family_pipeline(family, c=params["C"], gamma=params["gamma"])
    pipeline.fit(train_x, labels)
    if pipeline["svm"].fit_status_ != 0:
        raise RuntimeError(f"SVM fitting failed for {family}")
    return pipeline


def evaluate_one(pipeline, family, features, rows):
    scores_by_view, metric_by_view, records = {}, {}, []
    labels = np.asarray([int(row["label"]) for row in rows])
    categories = [row["category"] for row in rows]
    for view in VALIDATION_VIEWS:
        scores = pipeline.decision_function(features[view])
        predictions = pipeline.predict(features[view])
        scores_by_view[view] = scores
        metric_by_view[view] = evaluate(labels, predictions, scores, categories)
        for index, row in enumerate(rows):
            records.append({"sample_id": row["sample_id"], "source_id": row.get("source_id", ""),
                            "category": row["category"], "label": int(row["label"]),
                            "view": view, "score": float(scores[index]),
                            "prediction": int(predictions[index])})
    return metric_by_view, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/dataset.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/official_seed42.csv"))
    parser.add_argument("--families", nargs="+", choices=tuple(DEFAULT_FAMILIES),
                        default=list(DEFAULT_FAMILIES))
    parser.add_argument("--output", type=Path, default=Path("outputs/legacy_clip_aligned"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resnet-cache", type=Path, default=Path("data/cache/torch"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest = (root / args.manifest).resolve()
    split = (root / args.split).resolve()
    output = (root / args.output).resolve()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if output.exists():
        parser.error(f"Refusing to overwrite existing output directory: {output}")

    random.seed(42)
    np.random.seed(42)
    split_info = require_official_split(manifest, split)
    train_rows = load_partition(root, manifest, split, "train")
    validation_rows = load_partition(root, manifest, split, "validation")
    all_metrics, run_info = {}, {
        "manifest_sha256": digest(manifest), "split_sha256": digest(split),
        "split_status": split_info["status"], "train_count": len(train_rows),
        "validation_count": len(validation_rows), "training_views": ["canonical"],
        "training_samples_per_image": 1, "sample_weighting": "none (original legacy fit logic)",
        "validation_views": list(VALIDATION_VIEWS),
        "models": {},
    }
    fitted = {}
    for family in args.families:
        print(f"Preparing {family} features with CLIP baseline views", flush=True)
        train_features, train_feature_info = collect_views(
            train_rows, root, ("canonical",), family, args.batch_size, args.device,
            (root / args.resnet_cache).resolve())
        pipeline = train_one(family, DEFAULT_FAMILIES[family], train_features, train_rows)
        fitted[family] = pipeline
        run_info["models"][family] = {
            "C": DEFAULT_FAMILIES[family]["C"],
            "gamma": DEFAULT_FAMILIES[family]["gamma"],
            **train_feature_info,
        }
        del train_features

    # Validation image pixels are extracted only after all selected models are fitted.
    for family, pipeline in fitted.items():
        print(f"Scoring validation views for {family}", flush=True)
        validation_features, feature_info = collect_views(
            validation_rows, root, VALIDATION_VIEWS, family, args.batch_size,
            args.device, (root / args.resnet_cache).resolve())
        metrics_by_view, records = evaluate_one(pipeline, family, validation_features, validation_rows)
        family_dir = output / family
        family_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "family": family, "representation": run_info["models"][family]["representation"],
            "image_size": run_info["models"][family]["image_size"],
            "C": DEFAULT_FAMILIES[family]["C"], "gamma": DEFAULT_FAMILIES[family]["gamma"],
            "seed": 42, "train_count": len(train_rows), "validation_count": len(validation_rows),
            "train_views": ["canonical"], "sample_weighting": "none",
            "image_views": "CLIP baseline clip_baseline.images",
            "manifest_sha256": run_info["manifest_sha256"], "split_sha256": run_info["split_sha256"],
            "decision_threshold": 0.0, "feature_details": feature_info,
        }
        joblib.dump({"pipeline": pipeline, "metadata": metadata}, family_dir / "model.joblib")
        write_json(family_dir / "metrics.json", metrics_by_view)
        with (family_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        all_metrics[family] = metrics_by_view
        print(f"{family} canonical: " + json.dumps(metrics_by_view["canonical"]), flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run.json", run_info)
    print(json.dumps({"output": str(output), "canonical_metrics": {
        family: views["canonical"] for family, views in all_metrics.items()}}, indent=2))


if __name__ == "__main__":
    main()
