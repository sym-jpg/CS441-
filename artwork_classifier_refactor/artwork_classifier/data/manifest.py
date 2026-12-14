"""Scan data/raw and build the dataset manifest."""
import hashlib
import re
from pathlib import Path

from PIL import Image

from ..config import CATEGORIES, IMAGE_SUFFIXES
from .io import read_csv, sha256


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
        if path.suffix.lower() not in IMAGE_SUFFIXES:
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
