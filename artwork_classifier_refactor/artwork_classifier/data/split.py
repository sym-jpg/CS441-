"""Leakage-aware train/validation split."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from ..config import SEED


def split_rows(rows, seed=SEED):
    """Group by transitive source/group/hash links; never separate linked records."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    has_source = any(r.get("group_id") or r.get("source_id") for r in rows)
    for i, row in enumerate(rows):
        for field in ("group_id", "source_id", "sha256"):
            value = row.get(field)
            if value:
                key = (field, value)
                if key in seen:
                    parent[find(i)] = find(seen[key])
                seen[key] = i
    groups = np.array([find(i) for i in range(len(rows))])
    categories = [r["category"] for r in rows]
    grouped = has_source or len(set(groups)) < len(rows)
    if grouped:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train, validation = next(splitter.split(np.zeros(len(rows)), categories, groups))
        method = "StratifiedGroupKFold first fold (approximately 80/20)"
    else:
        train, validation = train_test_split(np.arange(len(rows)), test_size=0.2,
                                            stratify=categories, random_state=seed)
        method = "train_test_split stratified by original category"
    if set(categories[i] for i in train) != set(categories) or set(categories[i] for i in validation) != set(categories):
        raise ValueError("Split cannot preserve all categories; review group sizes")
    validation = set(validation)
    result = [dict(sample_id=r["sample_id"], split="validation" if i in validation else "train",
                   leakage_group=str(groups[i])) for i, r in enumerate(rows)]
    return result, method
