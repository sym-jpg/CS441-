"""Evaluate multiple CLIP and legacy models on one labeled test set."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from artwork_classifier_refactor.artwork_classifier.data.io import write_csv
from clip_baseline.images import (IMAGE_CONFIG, IMAGE_SUFFIXES, ClipEncoder, VALIDATION_VIEWS, image_views)


MODEL_TYPES = ("clip_json", "clip_checkpoint", "clip_svm", "legacy_joblib")
FOLDER_LABELS = {"AI": 1, "inpainting": 1, "real": 0}


def parse_model(value):
    """Parse NAME=TYPE=PATH; the path may contain additional '=' characters."""
    try:
        name, kind, path = value.split("=", 2)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected NAME=TYPE=PATH") from error
    if not name or not path or kind not in MODEL_TYPES:
        raise argparse.ArgumentTypeError("Expected NAME=TYPE=PATH with type " + ", ".join(MODEL_TYPES))
    return {"name": name, "kind": kind, "path": Path(path)}


def parse_checkpoint(value):
    name, _, path = value.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    return name, Path(path)


def collect_images(test_dir):
    """Label images by their top-level folder, treating inpainting as AI."""
    rows = []
    class_dirs = {p.name.casefold(): p for p in test_dir.iterdir() if p.is_dir()}
    for folder, label in FOLDER_LABELS.items():
        class_dir = class_dirs.get(folder.casefold())
        if class_dir is None:
            if folder == "inpainting":
                continue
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
                         "class_name": "AI" if label else "real", "source_folder": folder})
    if not any(row["label"] == 0 for row in rows) or not any(row["label"] == 1 for row in rows):
        raise ValueError("Test set must contain at least one image for each binary label")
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


def folder_metrics(folders, predictions):
    breakdown = {}
    for folder, label in FOLDER_LABELS.items():
        selected = predictions[folders == folder]
        if selected.size:
            rate_key = "ai_recall" if label else "real_false_positive_rate"
            breakdown[folder] = {"count": int(selected.size), "predicted_ai_count": int(selected.sum()),
                                 rate_key: float(selected.mean())}
    return breakdown


def _load_images(paths, view):
    return [image_views(path, (view,))[view] for path in paths]


def _batches(rows, view, batch_size):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        yield batch, _load_images([row["path"] for row in batch], view)


def score_embeddings(encoder, rows, batch_size, score, threshold):
    result = {}
    for view in VALIDATION_VIEWS:
        chunks = [score(encoder.encode(images)) for _, images in _batches(rows, view, batch_size)]
        result[view] = (np.concatenate(chunks), threshold)
    return result


def score_clip_json(model_path, rows, device, cache_dir, batch_size):
    from clip_baseline.__main__ import ai_scores

    model = json.loads(model_path.read_text(encoding="utf-8"))
    if model.get("image_config") != IMAGE_CONFIG:
        raise ValueError(f"CLIP model preprocessing does not match clip_baseline: {model_path}")
    encoder = ClipEncoder(device, cache_dir)
    threshold = float(model["classifier"]["threshold"])
    return score_embeddings(encoder, rows, batch_size, lambda features: ai_scores(model, features), threshold)


def score_clip_checkpoint(checkpoint_path, rows, device, cache_dir, batch_size):
    import torch
    from clip_baseline.finetune import ClipClassifier, load_backbone, restore_checkpoint, score_views

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    visual, transform = load_backbone(cache_dir)
    resolved_device = resolve_device(device, torch)
    classifier = ClipClassifier(visual, mode=payload["mode"]).to(resolved_device)
    restore_checkpoint(classifier, payload)
    paths = [row["path"] for row in rows]
    scores = score_views(classifier, transform, paths, rows, resolved_device, batch_size, workers=0)
    return {view: (values, float(payload["threshold"])) for view, values in scores.items()}


def score_clip_svm(model_path, checkpoint_path, rows, device, cache_dir, batch_size):
    from clip_baseline.svm import SVM_THRESHOLD, load_svm

    head, encoder = load_svm(model_path, checkpoint_path, cache_dir, device)
    return score_embeddings(encoder, rows, batch_size, head.decision_function, SVM_THRESHOLD)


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
        if spec["kind"] == "clip_svm":
            checkpoint = spec.get("checkpoint")
            if checkpoint is None:
                raise ValueError(f"Missing --clip-svm-checkpoint for {spec['name']}")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"CLIP SVM checkpoint not found: {checkpoint}")
    rows = collect_images(test_dir)
    all_scores = {}
    for spec in models:
        print(f"Scoring {spec['name']} ({spec['kind']}) ...", flush=True)
        if spec["kind"] == "clip_json":
            values = score_clip_json(spec["path"], rows, device, cache_dir, batch_size)
        elif spec["kind"] == "clip_checkpoint":
            values = score_clip_checkpoint(spec["path"], rows, device, cache_dir, batch_size)
        elif spec["kind"] == "clip_svm":
            values = score_clip_svm(spec["path"], spec["checkpoint"], rows, device, cache_dir, batch_size)
        else:
            values = score_legacy_joblib(spec["path"], rows, batch_size, device)
        all_scores[spec["name"]] = values

    output.mkdir(parents=True)
    prediction_rows = []
    labeled_images = [
        {"sample_id": row["sample_id"], "source_path": row["source_path"], "source_folder": row["source_folder"],
         "true_label": row["label"], "true_class": row["class_name"]}
        for row in rows
    ]
    folders = np.asarray([row["source_folder"] for row in rows])
    report = {
        "test_dir": str(test_dir),
        "source_folder_counts": dict(Counter(row["source_folder"] for row in rows)),
        "views": list(VALIDATION_VIEWS),
        "models": {},
    }
    labels = np.asarray([row["label"] for row in rows])
    for spec in models:
        model_name = spec["name"]
        model_report = {"kind": spec["kind"], "path": str(spec["path"]), "views": {}}
        if spec["kind"] == "clip_svm":
            model_report["checkpoint"] = str(spec["checkpoint"])
        report["models"][model_name] = model_report
        for view in VALIDATION_VIEWS:
            scores, threshold = all_scores[model_name][view]
            predictions = (scores >= threshold).astype(int)
            model_report["views"][view] = {
                **metrics(labels, predictions, scores),
                "threshold": float(threshold),
                "by_source_folder": folder_metrics(folders, predictions),
            }
            for i, row in enumerate(labeled_images):
                prediction_rows.append({**row,
                                        "model": model_name, "view": view,
                                        "score": float(scores[i]), "threshold": float(threshold),
                                        "prediction": int(predictions[i]),
                                        "predicted_class": "AI" if predictions[i] else "real"})
    report_path = output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "labels.csv", labeled_images, list(labeled_images[0]))
    write_csv(output / "predictions.csv", prediction_rows, list(prediction_rows[0]))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True,
                        help="Directory containing AI/, real/, and optionally inpainting/ subfolders")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory for predictions and metrics")
    parser.add_argument("--model", action="append", type=parse_model, required=True,
                        metavar="NAME=TYPE=PATH", help="Repeat for each model")
    parser.add_argument("--clip-svm-checkpoint", action="append", default=[], type=parse_checkpoint,
                        metavar="NAME=PATH", help="Pair a clip_svm model name with its fine-tuned last.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/clip"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    svm_models = {spec["name"]: spec for spec in args.model if spec["kind"] == "clip_svm"}
    for name, checkpoint in args.clip_svm_checkpoint:
        if name not in svm_models:
            parser.error(f"--clip-svm-checkpoint references an unknown clip_svm model: {name}")
        if "checkpoint" in svm_models[name]:
            parser.error(f"Duplicate --clip-svm-checkpoint for {name}")
        svm_models[name]["checkpoint"] = checkpoint
    try:
        report = evaluate(args.test_dir, args.model, args.output, args.device,
                          args.cache_dir, args.batch_size)
        print(json.dumps({name: data["views"]["canonical"]
                          for name, data in report["models"].items()}, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
