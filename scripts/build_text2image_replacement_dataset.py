"""Build a separate manifest and leakage-aware split for the 250-image T2I replacement run."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artwork_classifier_refactor.artwork_classifier.config import MANIFEST_FIELDS, SEED
from artwork_classifier_refactor.artwork_classifier.data.io import read_csv, sha256, write_csv, write_json
from artwork_classifier_refactor.artwork_classifier.data.split import split_rows

RAW = ROOT / "data/raw/filtered_pool/filtered_pool"
OLD_MANIFEST = ROOT / "data/manifests/dataset.csv"
NEW_COLLECTION = RAW / "text2image/manifest.csv"
NEW_README = RAW / "text2image/README.md"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
REVISION = "6741e22575b54f951881161506c48cb3665135d5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/t2i_replacement_20261211/input"))
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to replace existing dataset artifacts: {output}")
    output.mkdir(parents=True, exist_ok=True)

    old_rows = read_csv(OLD_MANIFEST)
    old_by_path = {row["path"]: row for row in old_rows if row["category"] in {"real", "text2image"}}
    with NEW_COLLECTION.open(newline="", encoding="utf-8-sig") as stream:
        new_collection = list(csv.DictReader(stream))
    new_by_name = {row["filename"]: row for row in new_collection}
    if len(new_by_name) != 250 or any(row["category"] != "text2image" or row["nsfw_visual_screen"] != "passed"
                                      for row in new_collection):
        raise ValueError("Expected 250 screened text2image records in the collection manifest")

    rows, provenance = [], []
    for category in ("real", "text2image"):
        category_dir = RAW / category
        paths = sorted(path for path in category_dir.rglob("*")
                       if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        expected = 500
        if len(paths) != expected:
            raise ValueError(f"Expected 500 {category} images, found {len(paths)}")
        for path in paths:
            relative = path.relative_to(ROOT).as_posix()
            digest = sha256(path)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height, mode, fmt = image.width, image.height, image.mode, image.format
            if category == "text2image" and path.name in new_by_name:
                source = new_by_name[path.name]
                source_path = Path(source["source_path"])
                source_number = source_path.parts[1]
                source_id = f"anipro:{int(source_number)}"
                group_id = source_id
                filename_id = source_path.stem
                generator_match = re.search(r"(SDXL|FLUX1|SD)_text2image", source_path.stem)
                generator = generator_match.group(1) if generator_match else ""
                provenance.append({"path": relative, "source_id": source_id, "group_id": group_id,
                    "official_path": source["source_path"], "official_filelist": "text2image_part001.zip.lst",
                    "dataset_revision": REVISION, "collection_screen": source["nsfw_visual_screen"]})
            elif relative in old_by_path:
                original = old_by_path[relative]
                if digest != original["sha256"]:
                    raise ValueError(f"Existing image hash changed: {relative}")
                source_id, group_id = original["source_id"], original["group_id"]
                filename_id, generator = original["filename_id"], original["generator"]
                provenance.append({"path": relative, "source_id": source_id, "group_id": group_id,
                    "official_path": "", "official_filelist": "", "dataset_revision": REVISION,
                    "collection_screen": ""})
            else:
                raise ValueError(f"Image is not described by either source manifest: {relative}")
            sample_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]
            rows.append(dict(sample_id=sample_id, path=relative, label=0 if category == "real" else 1,
                category=category, generator=generator, sha256=digest, source_id=source_id,
                group_id=group_id, filename_id=filename_id, width=width, height=height, mode=mode, format=fmt))

    rows.sort(key=lambda row: row["path"])
    if len({row["sample_id"] for row in rows}) != 1000:
        raise ValueError("Manifest sample IDs are not unique")
    source_ids = [row["source_id"] for row in rows]
    if not all(source_ids):
        raise ValueError("Every retained image needs a source ID for grouped evaluation")
    assignments, method = split_rows(rows, seed=SEED)
    manifest_path, split_path = output / "dataset.csv", output / "split_seed42.csv"
    write_csv(manifest_path, rows, MANIFEST_FIELDS)
    write_csv(split_path, assignments, ["sample_id", "split", "leakage_group"])
    count_map = Counter(f"{assignment['split']}/{row['category']}"
                        for row, assignment in zip(rows, assignments))
    metadata = {
        "status": "experimental", "provenance_confirmed": True, "seed": SEED,
        "method": method, "manifest_sha256": sha256(manifest_path), "split_sha256": sha256(split_path),
        "dataset_scope": "500 real + 250 retained AniPro text2image + 250 newly collected AniPro text2image",
        "counts": dict(count_map), "source_groups": len(set(source_ids)),
        "note": "Separate experiment split. New source IDs come from the supplied collection manifest; this run does not independently re-verify upstream archive bytes.",
    }
    write_json(split_path.with_suffix(".json"), metadata)
    write_csv(output / "provenance.csv", provenance, list(provenance[0]))
    shutil.copy2(NEW_COLLECTION, output / "new_text2image_collection.csv")
    shutil.copy2(NEW_README, output / "new_text2image_collection_README.md")
    print(json.dumps({"manifest": str(manifest_path), "split": str(split_path),
        "counts": metadata["counts"], "source_groups": metadata["source_groups"],
        "manifest_sha256": metadata["manifest_sha256"], "split_sha256": metadata["split_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
