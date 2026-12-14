"""`prepare`: scan data/raw, write manifest + provisional split + split metadata."""
import json
from collections import Counter
from pathlib import Path

from ..config import MANIFEST_FIELDS, SEED
from .io import sha256, write_csv
from .manifest import build_manifest
from .partition import approval_path
from .split import split_rows


def prepare_dataset(root: Path, manifest: Path, split: Path, provenance: Path | None):
    rows = build_manifest(root, provenance if provenance and provenance.exists() else None)
    assignments, method = split_rows(rows)
    write_csv(manifest, rows, MANIFEST_FIELDS)
    write_csv(split, assignments, ["sample_id", "split", "leakage_group"])
    metadata = {"status": "provisional", "provenance_confirmed": False, "seed": SEED,
                "method": method, "manifest_sha256": sha256(manifest),
                "split_sha256": sha256(split),
                "counts": dict(Counter(a["split"] + "/" + r["category"] for r, a in zip(rows, assignments)))}
    approval_path(split).write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
