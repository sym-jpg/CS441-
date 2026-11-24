"""Validate and recompute the recorded baseline metrics without training or images."""
import argparse
import json
from pathlib import Path

from ..data.io import read_csv, sha256
from ..data.partition import cross_partition_sources as overlap
from .metrics import evaluate


def verify_results(root: Path, directory: Path):
    report = json.loads((directory / "model.metrics.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "model.config.json").read_text(encoding="utf-8"))
    if config != report["metadata"]:
        raise ValueError("Saved configuration disagrees with metrics")
    manifest = root / config["manifest_path"]
    split = root / config["split_path"]
    if sha256(manifest) != config["manifest_sha256"] or sha256(split) != config["split_sha256"]:
        raise ValueError("Manifest/split checksum mismatch")
    approval = json.loads(split.with_suffix(".json").read_text(encoding="utf-8"))
    if approval["status"] != "official" or approval["provenance_confirmed"] is not True:
        raise ValueError("Split is not approved")
    rows = read_csv(manifest)
    assignments = read_csv(split)
    if overlap(rows, assignments):
        raise ValueError("Source-ID leakage in shared split")
    lookup = {r["sample_id"]: r for r in rows}
    expected = {r["sample_id"] for r in assignments if r["split"] == "validation"}
    predictions = read_csv(directory / "model.predictions.csv")
    actual = [r["sample_id"] for r in predictions]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Predictions must cover validation membership exactly once")
    for prediction in predictions:
        original = lookup[prediction["sample_id"]]
        if any(prediction[k] != original[k] for k in ("path", "label", "category", "source_id")):
            raise ValueError("Prediction metadata disagrees with manifest")
    metrics = evaluate([int(r["label"]) for r in predictions],
                       [int(r["prediction"]) for r in predictions],
                       [float(r["score"]) for r in predictions],
                       [r["category"] for r in predictions])
    if metrics != report["metrics"]:
        raise ValueError("Recomputed metrics disagree with recorded results")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--results", type=Path, default=Path("results/baseline_linear_seed42"))
    args = parser.parse_args()
    root = args.root.resolve()
    metrics = verify_results(root, root / args.results)
    print(json.dumps({"verification": "passed", "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
