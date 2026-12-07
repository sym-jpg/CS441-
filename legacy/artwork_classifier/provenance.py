"""Verify AniPro filenames against saved official lists before assigning source IDs.

Offline usage: python -m artwork_classifier.provenance [--apply]
No network calls, image changes, or model fitting are performed.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .dataset import CATEGORIES, read_csv, sha256, split_rows, write_csv

REVISION = "6741e22575b54f951881161506c48cb3665135d5"
BASE_URL = f"https://huggingface.co/datasets/YAN-LIU05/AniPro/resolve/{REVISION}"


def official_index(directory):
    index = defaultdict(list)
    counts = Counter()
    ids = defaultdict(set)
    lists = sorted(directory.glob("*.lst"))
    if len(lists) != 15:
        raise ValueError("Expected all 15 official file lists")
    for filelist in lists:
        for line in filelist.read_text(encoding="utf-8-sig").splitlines():
            path = PurePosixPath(line.strip().replace("\\", "/"))
            if not line.strip():
                continue
            category = path.parts[0]
            if category not in CATEGORIES:
                raise ValueError(f"Unexpected official category: {path}")
            if category == "real":
                if len(path.parts) != 2 or not path.stem.isdigit():
                    raise ValueError(f"Unexpected real path: {path}")
                source = path.stem
            else:
                if len(path.parts) != 3 or not path.parts[1].isdigit():
                    raise ValueError(f"Unexpected AI path: {path}")
                source = path.parts[1]
                embedded = re.findall(rf"{category}_(\d+)", path.name)
                if not embedded or any(int(number) != int(source) for number in embedded):
                    raise ValueError(f"Embedded number disagrees with official parent ID: {path}")
            if not 1 <= int(source) <= 5000:
                raise ValueError(f"Source outside 1..5000: {path}")
            counts[category] += 1
            ids[category].add(int(source))
            index[(category, path.name)].append({"official_path": str(path),
                "source_id": f"anipro:{int(source)}", "official_filelist": filelist.name})
    if any(counts[cat] != 5000 or ids[cat] != set(range(1, 5001)) for cat in CATEGORIES):
        raise ValueError("Official lists must cover IDs 1..5000 once in each category")
    return index


def match_row(row, index):
    name = PurePosixPath(row["path"]).name
    match = re.fullmatch(r"\d{4}_\d{4}_(.+)", name)
    if not match:
        raise ValueError(f"Unrecognized local prefix: {name}")
    matches = index.get((row["category"], match[1]), [])
    if len(matches) != 1:
        raise ValueError(f"Expected one exact official basename match, got {len(matches)}: {name}")
    return matches[0]


def overlap(rows, assignments):
    partitions = {r["sample_id"]: r["split"] for r in assignments}
    if len(partitions) != len(assignments) or set(partitions) != {r["sample_id"] for r in rows}:
        raise ValueError("Split membership must match the manifest exactly")
    sources = defaultdict(set)
    for row in rows:
        sources[row["source_id"]].add(partitions[row["sample_id"]])
    return sorted(source for source, parts in sources.items() if len(parts) > 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--apply", action="store_true", help="Update manifest, provenance and provisional split after all checks pass")
    args = parser.parse_args()
    root = args.root.resolve()
    evidence = root / "data/provenance/anipro"
    manifest = root / "data/manifests/dataset.csv"
    split = root / "data/splits/provisional_seed42.csv"
    rows = read_csv(manifest)
    original_fields = list(rows[0])
    index = official_index(evidence / "filelists")
    provenance = []
    # Verify every mapping and original image hash before writing any output.
    for row in rows:
        found = match_row(row, index)
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root / "data/raw") or sha256(path) != row["sha256"]:
            raise ValueError(f"Original image path/hash check failed: {row['path']}")
        row["source_id"] = found["source_id"]
        row["group_id"] = found["source_id"]
        provenance.append({"path": row["path"], "source_id": row["source_id"],
            "group_id": row["group_id"], **{k: found[k] for k in ("official_path", "official_filelist")},
            "dataset_revision": REVISION})
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_id"]].append(row)
    assignments, method = split_rows(rows, seed=42)
    # Use stable, descriptive source IDs in this dataset's split file.
    for row, assignment in zip(rows, assignments):
        assignment["leakage_group"] = row["group_id"]
    leaked = overlap(rows, assignments)
    if leaked:
        raise ValueError(f"Source leakage: {leaked}")
    previous = json.loads(split.with_suffix(".json").read_text())
    old_leaked = previous.get("previous_ungrouped_cross_partition_source_count")
    if old_leaked is None:
        old_leaked = len(overlap(rows, read_csv(split)))
    report = {"dataset_revision": REVISION, "mapping_method": "Exact category + original basename match after removing two four-digit local prefixes; ID from official path",
        "mapped_images": len(rows), "unmapped_images": 0, "ambiguous_images": 0,
        "unique_source_ids": len(groups),
        "group_size_counts": dict(Counter(len(value) for value in groups.values())),
        "category_combinations": dict(Counter("+".join(sorted({r['category'] for r in value})) for value in groups.values())),
        "previous_ungrouped_cross_partition_source_count": old_leaked,
        "new_cross_partition_source_count": len(leaked),
        "method": method, "seed": 42, "status": "provisional", "source_mapping_verified": True,
        "counts": dict(Counter(a["split"] + "/" + r["category"] for r, a in zip(rows, assignments))),
        "source_group_counts": dict(Counter(next(a["split"] for a in assignments if a["sample_id"] == value[0]["sample_id"]) for value in groups.values())),
        "evidence_sha256": {p.relative_to(evidence).as_posix(): sha256(p) for p in sorted(evidence.rglob("*")) if p.is_file() and (p.suffix == ".lst" or p.name == "dataset-card.md")}}
    print(json.dumps(report, indent=2))
    if args.apply:
        write_csv(root / "data/manifests/provenance.csv", provenance, list(provenance[0]))
        write_csv(manifest, rows, original_fields)
        write_csv(split, assignments, ["sample_id", "split", "leakage_group"])
        metadata = {**report, "provenance_confirmed": False,
            "approval_note": "Filename source mapping verified; team approval of shared split and broader provenance still pending.",
            "manifest_sha256": sha256(manifest), "split_sha256": sha256(split)}
        split.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (evidence / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
