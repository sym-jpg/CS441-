"""Grouped cross-validation folds: build them, verify them, reload archived ones."""
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from ..config import CV_FOLDS, SEED


def make_folds(rows, n_splits=CV_FOLDS, seed=SEED):
    """Stratify by category, group by source_id. Returns [(fit_idx, heldout_idx), ...]."""
    categories = np.array([r["category"] for r in rows])
    sources = np.array([r["source_id"] for r in rows])
    if any(not source for source in sources):
        raise ValueError("Source IDs are required")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(rows)), categories, sources))
    verify_folds(rows, folds)
    return folds


def verify_folds(rows, folds):
    """No source/group/hash leakage across a fold, all categories present, each row held out once."""
    categories = np.array([r["category"] for r in rows])
    seen = []
    for fit, heldout in folds:
        for field in ("source_id", "group_id", "sha256"):
            left = {rows[i][field] for i in fit if rows[i].get(field)}
            right = {rows[i][field] for i in heldout if rows[i].get(field)}
            if left & right:
                raise ValueError(f"Cross-fold leakage: {field}")
        if set(categories[fit]) != set(categories) or set(categories[heldout]) != set(categories):
            raise ValueError("CV fold missing an original category")
        seen.extend(heldout.tolist())
    if sorted(seen) != list(range(len(rows))):
        raise ValueError("Each training image must be held out exactly once")


def load_folds(rows, assignments, n_splits=CV_FOLDS):
    """Rebuild folds from an archived cv_assignments.csv (columns sample_id, source_id, heldout_fold)."""
    lookup = {row["sample_id"]: row for row in assignments}
    if len(lookup) != len(assignments) or set(lookup) != {r["sample_id"] for r in rows}:
        raise ValueError("Archived folds must cover exactly the approved training records")
    numbers = np.array([int(lookup[row["sample_id"]]["heldout_fold"]) for row in rows])
    if set(numbers) != set(range(1, n_splits + 1)):
        raise ValueError(f"Expected the {n_splits} archived folds")
    for row in rows:
        if lookup[row["sample_id"]]["source_id"] != row["source_id"]:
            raise ValueError("Source IDs changed")
    folds = [(np.flatnonzero(numbers != n), np.flatnonzero(numbers == n)) for n in range(1, n_splits + 1)]
    verify_folds(rows, folds)
    return folds


def assignment_rows(rows, folds):
    """Rows for cv_assignments.csv, ordered fold by fold."""
    return [{"sample_id": rows[i]["sample_id"], "source_id": rows[i]["source_id"],
             "category": rows[i]["category"], "heldout_fold": number}
            for number, (_, heldout) in enumerate(folds, 1) for i in heldout]


def fold_summaries(rows, folds):
    categories = np.array([r["category"] for r in rows])
    return [{"fold": number, "fit_count": len(fit), "heldout_count": len(heldout),
             "fit_categories": dict(Counter(categories[fit])),
             "heldout_categories": dict(Counter(categories[heldout])),
             "source_id_overlap": [], "duplicate_hash_overlap": [], "group_id_overlap": []}
            for number, (fit, heldout) in enumerate(folds, 1)]
