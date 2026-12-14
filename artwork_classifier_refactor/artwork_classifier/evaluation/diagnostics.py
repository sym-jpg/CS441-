"""Create PCA reconstruction and SVM decision-score diagnostics."""
import argparse
import html
import json
from pathlib import Path

import numpy as np

from ..config import DEFAULT_MANIFEST, DEFAULT_OFFICIAL_SPLIT
from ..data.io import write_csv
from ..data.partition import load_partition
from ..features.pixels import load_features
from ..models.pipeline import load_model

CATEGORY_COLORS = {
    "real": "#1f77b4",
    "inpainting": "#ff7f0e",
    "text2image": "#2ca02c",
}
SAMPLE_FIELDS = (
    "sample_id", "split", "category", "label", "prediction", "decision_score",
    "correct", "reconstruction_rmse",
)


def render_pca_svg(cumulative_variance, sample_rows, components):
    width, height = 1200, 720
    left, right, top, bottom = 85.0, 1135.0, 80.0, 285.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = bottom - tick * (bottom - top)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#dddddd"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick:.0%}</text>'
        )
    points = []
    count = len(cumulative_variance)
    for index, value in enumerate(cumulative_variance):
        x = left + index / max(count - 1, 1) * (right - left)
        y = bottom - float(value) * (bottom - top)
        points.append(f"{x:.1f},{y:.1f}")
    polyline_points = " ".join(points)
    parts.extend([
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333333"/>',
        f'<polyline points="{polyline_points}" fill="none" stroke="#2878b5" stroke-width="3"/>',
        f'<text x="{left}" y="{bottom + 20}" font-family="sans-serif" font-size="12">1</text>',
        f'<text x="{right}" y="{bottom + 20}" text-anchor="end" font-family="sans-serif" font-size="12">{count}</text>',
        f'<text x="{left - 45}" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 {left - 45} {(top + bottom) / 2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="13">Explained variance</text>',
        f'<text x="{(left + right) / 2:.1f}" y="{bottom + 42}" text-anchor="middle" font-family="sans-serif" font-size="13">Components</text>',
        f'<text x="{right}" y="{top - 12}" text-anchor="end" font-family="sans-serif" font-size="13">{components}: {float(cumulative_variance[-1]):.1%}</text>',
    ])
    plot_left, plot_right, plot_top, plot_bottom = 130.0, 1110.0, 385.0, 605.0
    category_centers = {"real": 290.0, "inpainting": 620.0, "text2image": 950.0}
    groups = {}
    for row in sample_rows:
        groups.setdefault((row["split"], row["category"]), []).append(
            float(row["reconstruction_rmse"])
        )
    max_rmse = max(float(row["reconstruction_rmse"]) for row in sample_rows)
    axis_max = max(0.05, np.ceil(max_rmse / 0.05) * 0.05)
    for tick in np.arange(0.0, axis_max + 1e-9, 0.05):
        y = plot_bottom - tick / axis_max * (plot_bottom - plot_top)
        parts.extend([
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="#dddddd"/>',
            f'<text x="{plot_left - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{tick:.2f}</text>',
        ])
    for category, center in category_centers.items():
        parts.append(
            f'<text x="{center}" y="{plot_bottom + 48}" text-anchor="middle" font-family="sans-serif" font-size="13" fill="{CATEGORY_COLORS[category]}">{category}</text>'
        )
        for split, offset, opacity in (("train", -38.0, 0.42), ("validation", 38.0, 0.82)):
            values = np.asarray(groups[(split, category)], dtype=float)
            minimum, first, median, third, maximum = np.percentile(
                values, (0, 25, 50, 75, 100)
            )
            x = center + offset
            y_min = plot_bottom - minimum / axis_max * (plot_bottom - plot_top)
            y_first = plot_bottom - first / axis_max * (plot_bottom - plot_top)
            y_median = plot_bottom - median / axis_max * (plot_bottom - plot_top)
            y_third = plot_bottom - third / axis_max * (plot_bottom - plot_top)
            y_max = plot_bottom - maximum / axis_max * (plot_bottom - plot_top)
            parts.extend([
                f'<line x1="{x:.1f}" y1="{y_min:.1f}" x2="{x:.1f}" y2="{y_max:.1f}" stroke="#333333"/>',
                f'<line x1="{x - 10:.1f}" y1="{y_min:.1f}" x2="{x + 10:.1f}" y2="{y_min:.1f}" stroke="#333333"/>',
                f'<line x1="{x - 10:.1f}" y1="{y_max:.1f}" x2="{x + 10:.1f}" y2="{y_max:.1f}" stroke="#333333"/>',
                f'<rect x="{x - 15:.1f}" y="{y_third:.1f}" width="30" height="{max(1.0, y_first - y_third):.1f}" fill="{CATEGORY_COLORS[category]}" fill-opacity="{opacity}" stroke="#333333"/>',
                f'<line x1="{x - 15:.1f}" y1="{y_median:.1f}" x2="{x + 15:.1f}" y2="{y_median:.1f}" stroke="#111111" stroke-width="2"/>',
                f'<text x="{x:.1f}" y="{plot_bottom + 20}" text-anchor="middle" font-family="sans-serif" font-size="11">{split}</text>',
            ])
    parts.extend([
        f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="#333333"/>',
        f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" stroke="#333333"/>',
        f'<text x="{plot_left - 50}" y="{(plot_top + plot_bottom) / 2:.1f}" transform="rotate(-90 {plot_left - 50} {(plot_top + plot_bottom) / 2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="13">RMSE</text>',
        "</svg>",
    ])
    return "\n".join(parts) + "\n"


def render_svm_svg(rows):
    width, height = 1100, 510
    left, right = 95.0, 1050.0
    row_y = {"real": 140.0, "inpainting": 275.0, "text2image": 410.0}
    scores = np.asarray([float(row["decision_score"]) for row in rows])
    low, high = float(scores.min()), float(scores.max())
    span = max(high - low, 1e-12)
    low -= 0.08 * span
    high += 0.08 * span
    zero_x = left + (0.0 - low) / (high - low) * (right - left)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{zero_x:.1f}" y1="60" x2="{zero_x:.1f}" y2="455" stroke="#333333" stroke-width="2" stroke-dasharray="6,5"/>',
        f'<text x="{zero_x:.1f}" y="52" text-anchor="middle" font-family="sans-serif" font-size="12">0</text>',
        '<circle cx="910" cy="38" r="5" fill="#1f77b4" stroke="#b2182b" stroke-width="2"/>',
        '<text x="923" y="42" font-family="sans-serif" font-size="12">Error</text>',
    ]
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-34.0, 34.0, size=len(rows))
    for category, center_y in row_y.items():
        parts.append(
            f'<text x="82" y="{center_y + 5:.1f}" text-anchor="end" font-family="sans-serif" font-size="14" fill="{CATEGORY_COLORS[category]}">{category}</text>'
        )
        parts.append(
            f'<line x1="{left}" y1="{center_y:.1f}" x2="{right}" y2="{center_y:.1f}" stroke="#dddddd"/>'
        )
    for row, offset in zip(rows, jitter):
        score = float(row["decision_score"])
        x = left + (score - low) / (high - low) * (right - left)
        y = row_y[row["category"]] + float(offset)
        correct = str(row["correct"]).lower() in {"true", "1"}
        stroke = "#b2182b" if not correct else "#ffffff"
        title = html.escape(
            f'{row["sample_id"]}: true={row["category"]}, prediction={row["prediction"]}, score={score:.4f}'
        )
        parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{CATEGORY_COLORS[row["category"]]}" stroke="{stroke}" stroke-width="2"><title>{title}</title></circle>'
        )
    parts.extend([
        f'<line x1="{left}" y1="455" x2="{right}" y2="455" stroke="#333333"/>',
        f'<text x="{left}" y="480" font-family="sans-serif" font-size="12">{low:.2f}</text>',
        f'<text x="{right}" y="480" text-anchor="end" font-family="sans-serif" font-size="12">{high:.2f}</text>',
        '<text x="570" y="480" text-anchor="middle" font-family="sans-serif" font-size="13">Score</text>',
        "</svg>",
    ])
    return "\n".join(parts) + "\n"


def _error_statistics(rows):
    statistics = {}
    for split in ("train", "validation"):
        for category in CATEGORY_COLORS:
            selected = [
                row for row in rows
                if row["split"] == split and row["category"] == category
            ]
            if not selected:
                continue
            errors = np.asarray([float(row["reconstruction_rmse"]) for row in selected])
            statistics[f"{split}/{category}"] = {
                "count": len(selected),
                "mean_rmse": float(errors.mean()),
                "median_rmse": float(np.median(errors)),
            }
    return statistics


def create_diagnostics(root, manifest, split, model_path, output_dir):
    root = Path(root).resolve()
    paths = [Path(manifest), Path(split), Path(model_path), Path(output_dir)]
    manifest, split, model_path, output_dir = [
        path if path.is_absolute() else root / path for path in paths
    ]
    output_files = (
        output_dir / "pca_reconstruction.svg",
        output_dir / "svm_validation_scores.svg",
        output_dir / "sample_diagnostics.csv",
        output_dir / "diagnostics.json",
    )
    if output_dir.exists() or any(path.exists() for path in output_files):
        raise FileExistsError(f"Refusing to overwrite diagnostics: {output_dir}")

    bundle = load_model(model_path)
    pipeline = bundle["pipeline"]
    if "pca" not in pipeline.named_steps or "svm" not in pipeline.named_steps:
        raise ValueError("Diagnostics require a fitted PCA/SVM pipeline")
    pca = pipeline.named_steps["pca"]
    image_size = int(bundle["metadata"]["image_size"])
    rows_by_split = {
        partition: load_partition(root, manifest, split, partition)
        for partition in ("train", "validation")
    }
    all_rows = []
    decision_scores = {}
    for partition, partition_rows in rows_by_split.items():
        features = load_features(partition_rows, root, size=image_size)
        reduced = pca.transform(features)
        reconstructed = pca.inverse_transform(reduced)
        residual = features - reconstructed
        rmse = np.sqrt(np.mean(np.square(residual), axis=1))
        predictions = pipeline.predict(features).astype(int)
        scores = np.asarray(pipeline.decision_function(features), dtype=float).reshape(-1)
        for index, row in enumerate(partition_rows):
            label = int(row["label"])
            all_rows.append({
                "sample_id": row["sample_id"],
                "split": partition,
                "category": row["category"],
                "label": label,
                "prediction": int(predictions[index]),
                "decision_score": float(scores[index]),
                "correct": int(label == int(predictions[index])),
                "reconstruction_rmse": float(rmse[index]),
            })
        if partition == "validation":
            decision_scores[partition] = [
                {key: value for key, value in row.items()
                 if key in {"sample_id", "category", "label", "prediction",
                            "decision_score", "correct"}}
                for row in all_rows[-len(partition_rows):]
            ]
    expected_groups = {
        (partition, category)
        for partition in ("train", "validation")
        for category in CATEGORY_COLORS
    }
    if not expected_groups.issubset({
        (row["split"], row["category"]) for row in all_rows
    }):
        raise ValueError("Train and validation partitions must contain all categories")
    cumulative_variance = pca.explained_variance_ratio_.cumsum()
    pca_svg = render_pca_svg(cumulative_variance, all_rows, int(pca.n_components_))
    svm_svg = render_svm_svg(decision_scores["validation"])
    summary = {
        "input_features": int(pca.n_features_in_),
        "pca_components": int(pca.n_components_),
        "cumulative_explained_variance_curve": [
            float(value) for value in cumulative_variance
        ],
        "rmse_by_split_category": _error_statistics(all_rows),
        "decision_threshold": 0.0,
        "train_count": sum(row["split"] == "train" for row in all_rows),
        "validation_count": len(decision_scores["validation"]),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    output_files[0].write_text(pca_svg, encoding="utf-8")
    output_files[1].write_text(svm_svg, encoding="utf-8")
    write_csv(output_files[2], all_rows, SAMPLE_FIELDS)
    output_files[3].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {
        "pca_svg": str(output_files[0]),
        "svm_svg": str(output_files[1]),
        "sample_csv": str(output_files[2]),
        "summary_json": str(output_files[3]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", type=Path, default=DEFAULT_OFFICIAL_SPLIT)
    parser.add_argument("--model", type=Path,
                        default=Path("outputs/reproduction/baseline/model.joblib"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/reproduction/baseline_model_diagnostics"))
    args = parser.parse_args()
    print(json.dumps(create_diagnostics(args.root, args.manifest, args.split,
                                        args.model, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
