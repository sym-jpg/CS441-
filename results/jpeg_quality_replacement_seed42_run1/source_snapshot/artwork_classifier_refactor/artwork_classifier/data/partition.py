"""Split approval gate, partition loading and integrity checks."""
from collections import defaultdict
from pathlib import Path

from ..config import CATEGORIES
from .io import read_csv, read_json, sha256


class SplitApprovalError(ValueError):
    """The split is not official / not confirmed / does not match the manifest."""


def approval_path(split: Path) -> Path:
    """Sidecar JSON describing a split (status, provenance_confirmed, checksums)."""
    return Path(split).with_suffix(".json")


def require_official_split(manifest: Path, split: Path) -> dict:
    """Return the approval metadata, or raise unless the split is official, confirmed and unchanged."""
    path = approval_path(split)
    if not path.exists():
        raise SplitApprovalError("Full training requires official split metadata")
    meta = read_json(path)
    if meta.get("status") != "official" or meta.get("provenance_confirmed") is not True:
        raise SplitApprovalError("Full training is blocked until provenance and official split are confirmed")
    if meta.get("manifest_sha256") != sha256(manifest) or meta.get("split_sha256") != sha256(split):
        raise SplitApprovalError("Official split/manifest checksum mismatch")
    return meta


def cross_partition_sources(rows, assignments):
    """source_ids that appear in more than one partition (should be empty)."""
    partitions = {r["sample_id"]: r["split"] for r in assignments}
    if len(partitions) != len(assignments) or set(partitions) != {r["sample_id"] for r in rows}:
        raise ValueError("Split membership must match the manifest exactly")
    sources = defaultdict(set)
    for row in rows:
        sources[row["source_id"]].add(partitions[row["sample_id"]])
    return sorted(source for source, parts in sources.items() if len(parts) > 1)


def load_partition(root, manifest, split, partition, verify_hashes=True):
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
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("Image path escapes project root")
        if verify_hashes and sha256(path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {row['path']}")
    return selected
