"""Audit saved validation predictions and estimate group-bootstrap intervals."""
import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import read_csv, write_csv
from .evaluation import evaluate
from .report import verify_results

BOOTSTRAP_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "human_fpr", "roc_auc")
ERROR_FIELDS = ("sample_id", "category", "actual_label", "predicted_label", "error_type",
                "decision_score", "source_id", "path")


def _prediction_arrays(rows):
    required = ("label", "prediction", "score", "category", "source_id")
    if any(any(not row.get(field) for field in required) for row in rows):
        raise ValueError("Predictions must include labels, scores, categories, and source IDs")
    labels = np.asarray([int(row["label"]) for row in rows])
    predictions = np.asarray([int(row["prediction"]) for row in rows])
    scores = np.asarray([float(row["score"]) for row in rows])
    categories = np.asarray([row["category"] for row in rows])
    groups = [row["source_id"] for row in rows]
    if not np.isin(labels, (0, 1)).all() or not np.isin(predictions, (0, 1)).all():
        raise ValueError("Labels and predictions must be binary")
    if not np.isfinite(scores).all():
        raise ValueError("Decision scores must be finite")
    return labels, predictions, scores, categories, groups


def build_error_records(rows):
    labels, predictions, scores, categories, groups = _prediction_arrays(rows)
    errors = []
    summary = {}
    for category in ("real", "inpainting", "text2image"):
        mask = categories == category
        if not mask.any():
            summary[category] = {"count": 0, "false_positives": 0, "false_negatives": 0}
            continue
        summary[category] = {
            "count": int(mask.sum()),
            "false_positives": int(((labels == 0) & (predictions == 1) & mask).sum()),
            "false_negatives": int(((labels == 1) & (predictions == 0) & mask).sum()),
        }
    for row, label, prediction, score in zip(rows, labels, predictions, scores):
        if label == prediction:
            continue
        errors.append({
            "sample_id": row["sample_id"],
            "category": row["category"],
            "actual_label": int(label),
            "predicted_label": int(prediction),
            "error_type": "false_positive" if label == 0 else "false_negative",
            "decision_score": float(score),
            "source_id": row["source_id"],
            "path": row["path"],
        })
    return errors, summary


def grouped_bootstrap(rows, replicates=2000, seed=42):
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    labels, predictions, scores, categories, groups = _prediction_arrays(rows)
    members = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    group_ids = sorted(members)
    if len(group_ids) < 2:
        raise ValueError("At least two independent source groups are required")

    point = evaluate(labels, predictions, scores, categories)
    draws = {name: [] for name in BOOTSTRAP_METRICS}
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled_groups = rng.integers(0, len(group_ids), size=len(group_ids))
        indices = np.fromiter(
            (index for group_index in sampled_groups for index in members[group_ids[group_index]]),
            dtype=np.int64,
        )
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size != 2:
            continue
        metrics = evaluate(sampled_labels, predictions[indices], scores[indices], categories[indices])
        for name in BOOTSTRAP_METRICS:
            value = metrics[name]
            if value is not None:
                draws[name].append(value)

    minimum_valid = int(replicates * 0.95)
    if any(len(values) < minimum_valid for values in draws.values()):
        raise ValueError("Too many bootstrap replicates omitted a required metric")
    return {
        "resampling_unit": "source_id cluster",
        "interval_method": "percentile bootstrap",
        "confidence_level": 0.95,
        "replicates_requested": replicates,
        "valid_replicates": min(len(values) for values in draws.values()),
        "source_group_count": len(group_ids),
        "seed": seed,
        "metrics": {
            name: {
                "estimate": point[name],
                "ci_95": [
                    float(np.percentile(draws[name], 2.5)),
                    float(np.percentile(draws[name], 97.5)),
                ],
            }
            for name in BOOTSTRAP_METRICS
        },
    }


def analyze_results(root, result_dir, output_prefix, replicates=2000, seed=42):
    root = Path(root).resolve()
    result_dir = Path(result_dir)
    if not result_dir.is_absolute():
        result_dir = root / result_dir
    verify_results(root, result_dir)
    rows = read_csv(result_dir / "model.predictions.csv")
    errors, category_counts = build_error_records(rows)
    bootstrap = grouped_bootstrap(rows, replicates=replicates, seed=seed)
    prefix = Path(output_prefix)
    if not prefix.is_absolute():
        prefix = root / prefix
    error_path = prefix.with_name(prefix.name + "_errors.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    if error_path.exists() or summary_path.exists():
        raise FileExistsError("Refusing to overwrite an existing prediction audit")
    write_csv(error_path, errors, ERROR_FIELDS)
    summary = {
        "scope": "Previously evaluated official validation set; not an independent final test",
        "n_images": len(rows),
        "n_errors": len(errors),
        "error_counts_by_category": category_counts,
        "metrics_uncertainty": bootstrap,
        "interpretation": (
            "Source-cluster bootstrap intervals are descriptive only because this validation "
            "set has already been reused for model evaluation and selection."
        ),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"errors": str(error_path), "summary": str(summary_path), "n_errors": len(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--results", type=Path, default=Path("results/baseline_linear_seed42"))
    parser.add_argument("--output-prefix", type=Path, default=Path("reports/baseline_validation"))
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = analyze_results(args.root, args.results, args.output_prefix,
                             replicates=args.bootstrap_replicates, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
