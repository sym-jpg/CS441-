"""Fast end-to-end checks on a tiny synthetic dataset (no real images or torch needed)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PACKAGE_PARENT = Path(__file__).resolve().parents[1]


def make_dataset(root: Path, sources=30):
    rng = np.random.default_rng(0)
    (root / "data/manifests").mkdir(parents=True)
    rows = []
    for sid in range(1, sources + 1):
        for category in ("real", "inpainting", "text2image"):
            folder = root / "data/raw" / category
            folder.mkdir(parents=True, exist_ok=True)
            extension = "jpg" if category == "real" else "png"
            relative = f"data/raw/{category}/{sid:04d}_{sid:04d}_{category}_{sid}.{extension}"
            pixels = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / relative)
            rows.append({"path": relative, "source_id": f"s:{sid}", "group_id": f"s:{sid}"})
    with open(root / "data/manifests/provenance.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "source_id", "group_id"])
        writer.writeheader()
        writer.writerows(rows)


def cli(root, *args):
    return subprocess.run([sys.executable, "-m", "artwork_classifier", *args], cwd=root, text=True,
                          capture_output=True, env={"PYTHONPATH": str(PACKAGE_PARENT), "PATH": ""})


@pytest.fixture()
def project(tmp_path):
    make_dataset(tmp_path)
    return tmp_path


def test_prepare_then_smoke(project):
    prepared = cli(project, "prepare", "--provenance", "data/manifests/provenance.csv")
    assert prepared.returncode == 0, prepared.stderr
    meta = json.loads(prepared.stdout)
    assert meta["status"] == "provisional"
    smoke = cli(project, "smoke")
    assert smoke.returncode == 0, smoke.stderr
    for name in ("model.joblib", "model.metrics.json", "model.predictions.csv", "model.verification.json"):
        assert (project / "outputs/smoke" / name).exists()
    predicted = cli(project, "predict", "--model", "outputs/smoke/model.joblib",
                    "--image", "data/raw/real/0001_0001_real_1.jpg")
    assert predicted.returncode == 0, predicted.stderr
    assert json.loads(predicted.stdout)["category"] in {"Human", "AI"}


def test_full_training_is_blocked_until_split_is_official(project):
    cli(project, "prepare", "--provenance", "data/manifests/provenance.csv")
    result = cli(project, "train")
    assert result.returncode != 0
    assert "official" in result.stderr


def test_cv_folds_never_leak_sources(project):
    from artwork_classifier.data.io import read_csv
    from artwork_classifier.data.manifest import build_manifest
    from artwork_classifier.experiments import cv

    rows = build_manifest(project, project / "data/manifests/provenance.csv")
    folds = cv.make_folds(rows)
    assert len(folds) == 5
    for fit, heldout in folds:
        assert {rows[i]["source_id"] for i in fit}.isdisjoint({rows[i]["source_id"] for i in heldout})
