"""Evaluate multiple CLIP and legacy models on one AI/real test set."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from clip_baseline.images import (IMAGE_CONFIG, ClipEncoder, VALIDATION_VIEWS, image_views)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_model(value):
    """Parse NAME=TYPE=PATH; the path may contain additional '=' characters."""
    try:
        name, kind, path = value.split("=", 2)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected NAME=TYPE=PATH") from error
    if not name or not path or kind not in {"clip_json", "clip_checkpoint", "legacy_joblib"}:
        raise argparse.ArgumentTypeError(
            "Model type must be clip_json, clip_checkpoint, or legacy_joblib")
    return {"name": name, "kind": kind, "path": Path(path)}


def collect_images(test_dir):
    """Read files below AI/ and real/, validating class folders and formats."""
    rows = []
    for folder, label in (("AI", 1), ("real", 0)):
        class_dir = next((p for p in test_dir.iterdir()
                          if p.is_dir() and p.name.casefold() == folder.casefold()), None)
        if class_dir is None:
            raise FileNotFoundError(f"Missing required test folder: {test_dir / folder}")
        for path in sorted(class_dir.rglob("*"), key=lambda p: p.as_posix().casefold()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported file in {class_dir.name}: {path}")
            relative = path.relative_to(test_dir).as_posix()
            sample_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]
            rows.append({"sample_id": sample_id,
                         "source_path": relative, "path": path, "label": label,
                         "class_name": "AI" if label else "real"})
    if not any(row["label"] == 0 for row in rows) or not any(row["label"] == 1 for row in rows):
        raise ValueError("Test set must contain at least one image in each class folder")
    return rows


def metrics(labels, predictions, scores):
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "count": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "ai_precision": float(precision_score(labels, predictions, zero_division=0)),
        "ai_recall": float(recall_score(labels, predictions, zero_division=0)),
        "ai_f1": float(f1_score(labels, predictions, zero_division=0)),
        "auroc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "real_false_positive_rate": float(fp / (tn + fp)) if tn + fp else None,
        "confusion_matrix_true_rows_predicted_columns_real_ai": matrix.tolist(),
    }


def _load_images(paths, view):
    return [image_views(path, (view,))[view] for path in paths]


def _batches(rows, view, batch_size):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        yield batch, _load_images([row["path"] for row in batch], view)


def score_clip_json(model_path, rows, device, cache_dir, batch_size):
    from scipy.special import expit

    model = json.loads(model_path.read_text(encoding="utf-8"))
    if model.get("image_config") != IMAGE_CONFIG:
        raise ValueError(f"CLIP model preprocessing does not match clip_baseline: {model_path}")
    encoder = ClipEncoder(device, cache_dir)
    coefficients = np.asarray(model["coefficients"], dtype=np.float32)
    threshold = float(model["classifier"]["threshold"])
    result = {}
    for view in VALIDATION_VIEWS:
        scores = []
        for _, images in _batches(rows, view, batch_size):
            embeddings = encoder.encode(images)
            scores.extend(expit(embeddings @ coefficients + model["intercept"]).tolist())
        result[view] = (np.asarray(scores), threshold)
    return result


def score_clip_checkpoint(checkpoint_path, rows, device, cache_dir, batch_size):
    import torch
    from clip_baseline.finetune import ClipClassifier, load_backbone, restore_checkpoint

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    visual, transform = load_backbone(cache_dir)
    classifier = ClipClassifier(visual, mode=payload["mode"])
    restore_checkpoint(classifier, payload)
    resolved_device = resolve_device(device, torch)
    classifier.eval().to(resolved_device)
    result = {}
    with torch.inference_mode():
        for view in VALIDATION_VIEWS:
            scores = []
            for _, images in _batches(rows, view, batch_size):
                pixels = torch.stack([transform(image) for image in images]).to(resolved_device)
                scores.extend(torch.sigmoid(classifier(pixels)).cpu().numpy().tolist())
            result[view] = (np.asarray(scores), float(payload["threshold"]))
    return result


def resolve_device(name, torch):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    return torch.device(name)


def score_legacy_joblib(model_path, rows, batch_size, device_name):
    """Score old sklearn bundles: pixel models or frozen ResNet50 pipelines."""
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
        raise ValueError(f"Not a supported legacy model bundle: {model_path}")
    pipeline, metadata = bundle["pipeline"], bundle["metadata"]
    representation = str(metadata.get("representation", "")).lower()
    if "resnet" in representation:
        import torch
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        transform = weights.transforms()
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        model.requires_grad_(False).eval()
        device = resolve_device(device_name, torch)
        model.to(device)
    elif "pixel" in representation:
        model = transform = device = None
    else:
        raise ValueError(f"Unknown legacy model representation in {model_path}: {representation}")

    result = {}
    for view in VALIDATION_VIEWS:
        view_scores = []
        for _, images in _batches(rows, view, batch_size):
            if "resnet" in representation:
                with torch.inference_mode():
                    features = model(torch.stack([transform(image) for image in images]).to(device))
                features = features.float().cpu().numpy()
            else:
                size = int(metadata["image_size"])
                features = np.stack([
                    np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
                    .reshape(-1) / 255.0 for image in images])
            view_scores.extend(np.ravel(pipeline.decision_function(features)).tolist())
        result[view] = (np.asarray(view_scores), 0.0)
    return result


def evaluate(test_dir, models, output, device="auto", cache_dir=Path("data/cache/clip"), batch_size=16):
    test_dir, output = test_dir.resolve(), output.resolve()
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory does not exist: {test_dir}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    if not models:
        raise ValueError("Pass at least one --model NAME=TYPE=PATH")
    if len({model["name"] for model in models}) != len(models):
        raise ValueError("Model names must be unique")
    for spec in models:
        if not spec["path"].is_file():
            raise FileNotFoundError(f"Model file not found: {spec['path']}")
    rows = collect_images(test_dir)
    all_scores = {}
    for spec in models:
        print(f"Scoring {spec['name']} ({spec['kind']}) ...", flush=True)
        if spec["kind"] == "clip_json":
            values = score_clip_json(spec["path"], rows, device, cache_dir, batch_size)
        elif spec["kind"] == "clip_checkpoint":
            values = score_clip_checkpoint(spec["path"], rows, device, cache_dir, batch_size)
        else:
            values = score_legacy_joblib(spec["path"], rows, batch_size, device)
        all_scores[spec["name"]] = values

    output.mkdir(parents=True)
    prediction_rows, report = [], {"test_dir": str(test_dir), "views": list(VALIDATION_VIEWS), "models": {}}
    labels = np.asarray([row["label"] for row in rows])
    for spec in models:
        model_name = spec["name"]
        report["models"][model_name] = {"kind": spec["kind"], "path": str(spec["path"]), "views": {}}
        for view in VALIDATION_VIEWS:
            scores, threshold = all_scores[model_name][view]
            predictions = (scores >= threshold).astype(int)
            report["models"][model_name]["views"][view] = metrics(labels, predictions, scores)
            report["models"][model_name]["views"][view]["threshold"] = float(threshold)
            for i, row in enumerate(rows):
                prediction_rows.append({"sample_id": row["sample_id"], "source_path": row["source_path"],
                                        "true_label": row["label"], "true_class": row["class_name"],
                                        "model": model_name, "view": view,
                                        "score": float(scores[i]), "threshold": float(threshold),
                                        "prediction": int(predictions[i]),
                                        "predicted_class": "AI" if predictions[i] else "real"})
    report_path = output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    prediction_path = output / "predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True,
                        help="Directory containing AI/ and real/ subfolders")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory for predictions and metrics")
    parser.add_argument("--model", action="append", type=parse_model, required=True,
                        metavar="NAME=TYPE=PATH", help="Repeat for each model")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/clip"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        report = evaluate(args.test_dir, args.model, args.output, args.device,
                          args.cache_dir, args.batch_size)
        print(json.dumps({name: data["views"]["canonical"]
                          for name, data in report["models"].items()}, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
