import argparse
import json
import platform
from collections import Counter
from pathlib import Path

import sklearn

from .dataset import FIELDS, build_manifest, load_partition, sha256, split_rows, write_csv
from .evaluation import evaluate
from .model import make_pipeline, predict_image, save_model
from .preprocessing import load_features


def main():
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
    train = load_partition(root, manifest, split, "train")
    validation = load_partition(root, manifest, split, "validation")
    smoke = args.command == "smoke"
    if smoke:
        train = [r for cat in ("real", "inpainting", "text2image") for r in [x for x in train if x["category"] == cat][:8]]
        validation = [r for cat in ("real", "inpainting", "text2image") for r in [x for x in validation if x["category"] == cat][:4]]
        model = root / "outputs/smoke/model.joblib"
    components = 5 if smoke else args.components
    if not 0 < components < min(len(train), 64 * 64 * 3):
        parser.error("PCA components must be positive and smaller than training sample/feature counts")
    pipeline = make_pipeline(components, args.kernel, args.c, args.gamma)
    pipeline.fit(load_features(train, root), [int(r["label"]) for r in train])
    features = load_features(validation, root)
    predictions = pipeline.predict(features)
    scores = pipeline.decision_function(features)
    metrics = evaluate([int(r["label"]) for r in validation], predictions, scores,
                       [r["category"] for r in validation])
    metadata = {"smoke_test": smoke, "image_size": 64, "seed": 42,
                "components": components, "kernel": args.kernel, "C": args.c, "gamma": args.gamma,
                "train_count": len(train), "validation_count": len(validation),
                "manifest_sha256": sha256(manifest), "split_sha256": sha256(split),
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "preprocessing": "EXIF orientation; alpha on white; RGB; stretch 64x64 Lanczos; float32 /255"}
    save_model(model, pipeline, metadata)
    model.with_suffix(".metrics.json").write_text(json.dumps({"metadata": metadata, "metrics": metrics}, indent=2) + "\n")
    write_csv(model.with_suffix(".predictions.csv"), [dict(sample_id=r["sample_id"], label=r["label"],
              prediction=int(p), score=float(s)) for r, p, s in zip(validation, predictions, scores)],
              ["sample_id", "label", "prediction", "score"])
    print(json.dumps(metrics, indent=2))
    print(f"Saved {model}")


if __name__ == "__main__":
    main()
