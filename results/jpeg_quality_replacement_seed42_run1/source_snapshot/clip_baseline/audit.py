import csv
from collections import Counter, defaultdict

import numpy as np

from artwork_classifier_refactor.artwork_classifier.config import CATEGORIES
from artwork_classifier_refactor.artwork_classifier.evaluation.metrics import evaluate

CATEGORY_SHARE = {"real": 0.5, "inpainting": 0.25, "text2image": 0.25}
FRAMING = {"close_up", "upper_body", "full_body", "other"}
BACKGROUND = {"plain", "detailed", "unclear"}
THRESHOLD = 0.5


def aspect(row):
    ratio = int(row["width"]) / int(row["height"])
    if ratio < 0.9:
        return "portrait"
    if ratio > 1.1:
        return "landscape"
    return "square"


def read_content(path, sample_ids):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"sample_id", "framing", "background"}.issubset(reader.fieldnames or ()):
            raise ValueError("Content CSV must include sample_id, framing and background")
        annotations = {}
        for row in reader:
            sample_id = row["sample_id"]
            if sample_id not in sample_ids or sample_id in annotations:
                raise ValueError(f"Unknown or duplicate content sample_id: {sample_id}")
            if row["framing"] not in FRAMING or row["background"] not in BACKGROUND:
                raise ValueError(f"Invalid framing or background for {sample_id}")
            annotations[sample_id] = (row["framing"], row["background"])
    return annotations


def composition(row, annotations):
    return "/".join(annotations.get(row["sample_id"], ("unlabeled",)))


def category_counts(rows, values):
    counts = Counter((value, row["category"]) for row, value in zip(rows, values))
    return {value: {category: counts[value, category] for category in CATEGORIES}
            for value in sorted(set(values))}


def training_weights(rows, annotations):
    if annotations is None:
        name, strata = "aspect", [aspect(row) for row in rows]
    else:
        missing = sum(row["sample_id"] not in annotations for row in rows)
        if missing:
            raise ValueError(f"Content annotations missing for {missing} training images")
        name, strata = "framing_background", [composition(row, annotations) for row in rows]

    totals = Counter(row["category"] for row in rows)
    if set(totals) not in (set(CATEGORIES), {"real", "text2image"}):
        raise ValueError("Training requires real/text2image, optionally with inpainting")
    categories = tuple(c for c in CATEGORIES if c in totals)
    shares = CATEGORY_SHARE if set(totals) == set(CATEGORIES) else {"real": 0.5, "text2image": 0.5}
    counts = category_counts(rows, strata)
    common_mass = {stratum: min(cells[c] / totals[c] for c in categories)
                   for stratum, cells in counts.items()}
    overlap = sum(common_mass.values())
    target = {stratum: mass / overlap if overlap else 0.0 for stratum, mass in common_mass.items()}
    # Retain class-balanced weight when some content strata lack a category.
    matched_share = sum(common_mass[stratum] > 0 for stratum in strata) / len(rows)
    weights = len(rows) * np.array([
        shares[row["category"]] * (
            matched_share * target[stratum] / counts[stratum][row["category"]]
            + (1 - matched_share) / totals[row["category"]]
        )
        for row, stratum in zip(rows, strata)
    ])
    return weights, {
        "stratified_by": name,
        "category_shares": shares,
        "counts": counts,
        "target_stratum_shares": target,
        "matched_strata_weight_share": matched_share,
        "fit_images": len(rows),
        "zero_weight_images": int(np.count_nonzero(weights == 0)),
        "fit_original_format_counts": category_counts(rows, [row["format"] for row in rows]),
        "effective_sample_size": float(weights.sum() ** 2 / np.square(weights).sum()),
    }


def metrics(rows, scores, threshold=THRESHOLD):
    labels = np.array([int(row["label"]) for row in rows])
    categories = [row["category"] for row in rows]
    predictions = scores >= threshold
    human = labels == 0
    ai = labels == 1
    result = {"count": len(rows), "human_count": int(human.sum()), "ai_count": int(ai.sum())}
    if human.any() and ai.any():
        result.update(evaluate(labels, predictions, scores, categories))
    else:
        result.update({
            "accuracy": float((labels == predictions).mean()),
            "balanced_accuracy": None,
            "roc_auc": None,
            "human_fpr": float(predictions[human].mean()) if human.any() else None,
            "recall": float(predictions[ai].mean()) if ai.any() else None,
        })
    return result


def dataset_audit(train, validation, annotations):
    formats = {name: category_counts(rows, [row["format"] for row in rows])
               for name, rows in (("train", train), ("validation", validation))}
    shortcut = {fmt: (counts["inpainting"] + counts["text2image"]) / sum(counts.values())
                for fmt, counts in formats["train"].items()}
    prior = sum(int(row["label"]) for row in train) / len(train)
    shortcut_scores = np.array([shortcut.get(row["format"], prior) for row in validation])
    report = {
        "original_format_counts": formats,
        "aspect_counts": {name: category_counts(rows, [aspect(row) for row in rows])
                          for name, rows in (("train", train), ("validation", validation))},
        "format_only_reference": {
            "train_ai_frequency_by_format": shortcut,
            "validation": metrics(validation, shortcut_scores),
        },
    }
    if annotations is not None:
        report["composition_counts"] = {
            name: category_counts(rows, [composition(row, annotations) for row in rows])
            for name, rows in (("train", train), ("validation", validation))
        }
    return report


def grouped_metrics(rows, scores, values, threshold=THRESHOLD):
    groups = defaultdict(list)
    for index, value in enumerate(values):
        groups[value].append(index)
    return {value: metrics([rows[i] for i in indexes], scores[indexes], threshold)
            for value, indexes in sorted(groups.items())}


def validation_audit(rows, scores_by_view, annotations, *, threshold=THRESHOLD):
    canonical = scores_by_view["canonical"]
    report = {
        "canonical": metrics(rows, canonical, threshold),
        "by_original_format": grouped_metrics(rows, canonical, [row["format"] for row in rows], threshold),
        "by_aspect": grouped_metrics(rows, canonical, [aspect(row) for row in rows], threshold),
        "paired_stress_tests": {},
    }
    if annotations is not None:
        labels = [annotations.get(row["sample_id"], ("unlabeled", "unlabeled")) for row in rows]
        report["by_framing"] = grouped_metrics(rows, canonical, [framing for framing, _ in labels], threshold)
        report["by_background"] = grouped_metrics(rows, canonical, [background for _, background in labels], threshold)
        report["by_composition"] = grouped_metrics(
            rows, canonical, [composition(row, annotations) for row in rows], threshold
        )

    categories = np.array([row["category"] for row in rows])
    formats = np.array([row["format"] for row in rows])
    for view, scores in scores_by_view.items():
        if view == "canonical":
            continue
        flips = (scores >= threshold) != (canonical >= threshold)
        changed = np.abs(scores - canonical)
        report["paired_stress_tests"][view] = {
            "metrics": metrics(rows, scores, threshold),
            "flip_rate": float(flips.mean()),
            "mean_absolute_ai_score_change": float(changed.mean()),
            "flip_rate_by_category": {c: float(flips[categories == c].mean()) for c in sorted(set(categories))},
            "by_original_format": grouped_metrics(rows, scores, formats.tolist(), threshold),
        }

    by_source = defaultdict(lambda: defaultdict(list))
    for row, score in zip(rows, canonical):
        if row["source_id"]:
            by_source[row["source_id"]][row["category"]].append(float(score))
    report["linked_source_ranking"] = {}
    for category in ("inpainting", "text2image"):
        differences = [ai - human for source in by_source.values()
                       for ai in source[category] for human in source["real"]]
        report["linked_source_ranking"][category] = {
            "pair_count": len(differences),
            "ai_score_higher_rate": float(np.mean(np.array(differences) > 0)) if differences else None,
        }
    return report
