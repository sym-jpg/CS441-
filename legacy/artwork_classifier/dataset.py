import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CATEGORIES = {"real": 0, "inpainting": 1, "text2image": 1}
FIELDS = ["sample_id", "path", "label", "category", "generator", "sha256", "source_id",
          "group_id", "filename_id", "width", "height", "mode", "format"]


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(root: Path, provenance: Path | None = None):
    """Optional provenance CSV: path,source_id,group_id; IDs must be global."""
    source_rows = read_csv(provenance) if provenance else []
    if len({r["path"] for r in source_rows}) != len(source_rows):
        raise ValueError("Duplicate paths in provenance")
    sources = {r["path"]: r for r in source_rows}
    rows = []
    for path in sorted((root / "data/raw").rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
            raise ValueError(f"Unexpected file: {path}")
        category = path.parent.name
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        relative = path.relative_to(root).as_posix()
        generator = re.search(r"(SDXL|FLUX1|SD)_(?:inpainting|text2image)", path.stem)
        digest = sha256(path)
        with Image.open(path) as image:
            image.load()
            row = dict(sample_id=hashlib.sha256(relative.encode()).hexdigest()[:20], path=relative,
                       label=CATEGORIES[category], category=category,
                       generator=generator[1] if generator else "", sha256=digest,
                       source_id=sources.get(relative, {}).get("source_id", ""),
                       group_id=sources.get(relative, {}).get("group_id", ""),
                       filename_id=re.sub(r"^\d+_\d+_", "", path.stem),
                       width=image.width, height=image.height, mode=image.mode, format=image.format)
        rows.append(row)
    if not rows:
        raise ValueError("No images found")
    unknown = set(sources) - {r["path"] for r in rows}
    if unknown:
        raise ValueError(f"Provenance paths not found: {sorted(unknown)}")
    return rows


def split_rows(rows, seed=42):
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


def load_partition(root, manifest, split, partition):
    rows = read_csv(manifest)
    assignments = read_csv(split)
    ids = [r["sample_id"] for r in rows]
    split_ids = [r["sample_id"] for r in assignments]
    if len(set(ids)) != len(ids) or len(set(split_ids)) != len(split_ids) or set(ids) != set(split_ids):
        raise ValueError("Manifest and split must contain identical unique sample IDs")
    if any(r["split"] not in {"train", "validation"} for r in assignments):
        raise ValueError("Unknown split partition")
    if any(r["category"] not in CATEGORIES or int(r["label"]) != CATEGORIES[r["category"]] for r in rows):
        raise ValueError("Manifest category/label mapping is inconsistent")
    lookup = {r["sample_id"]: r["split"] for r in assignments}
    # Validate links even for externally supplied shared splits.
    links = {}
    for row in rows:
        for field in ("sha256", "group_id", "source_id"):
            if row.get(field):
                key = (field, row[field])
                value = lookup[row["sample_id"]]
                if key in links and links[key] != value:
                    raise ValueError(f"Leakage across partitions: {field}")
                links[key] = value
    selected = [r for r in rows if lookup[r["sample_id"]] == partition]
    if not selected:
        raise ValueError(f"Empty partition: {partition}")
    for row in selected:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Image path escapes project root")
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {row['path']}")
    return selected
