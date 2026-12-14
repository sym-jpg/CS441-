import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from artwork_classifier_refactor.artwork_classifier.data.io import read_csv, sha256, write_csv, write_json
from artwork_classifier_refactor.artwork_classifier.data.partition import load_partition

from clip_baseline.__main__ import PROJECT, main
from clip_baseline.audit import CATEGORY_SHARE, aspect, dataset_audit, training_weights
from clip_baseline.images import PADDING, VALIDATION_VIEWS, image_views


class ClipBaselineTests(unittest.TestCase):
    def test_official_aspect_weights_retain_all_jpegs(self):
        manifest = PROJECT / "data/manifests/dataset.csv"
        split = PROJECT / "data/splits/official_seed42.csv"
        train = load_partition(PROJECT, manifest, split, "train", verify_hashes=False)
        validation = load_partition(PROJECT, manifest, split, "validation", verify_hashes=False)
        report = dataset_audit(train, validation, None)
        self.assertEqual(report["format_only_reference"]["validation"]["balanced_accuracy"], 0.87)

        weights, balance = training_weights(train, None)
        self.assertEqual(balance["fit_images"], 800)
        self.assertEqual(balance["fit_original_format_counts"]["JPEG"]["real"], 299)
        self.assertAlmostEqual(weights.sum(), 800)
        self.assertTrue((weights > 0).all())
        for bucket in ("portrait", "landscape", "square"):
            totals = {c: sum(weight for row, weight in zip(train, weights)
                             if aspect(row) == bucket and row["category"] == c) for c in CATEGORY_SHARE}
            for category, target in CATEGORY_SHARE.items():
                self.assertAlmostEqual(totals[category] / sum(totals.values()), target)

        annotations = {row["sample_id"]: ("full_body", "detailed") for row in train}
        rare_id = next(row["sample_id"] for row in train if row["format"] == "JPEG")
        annotations[rare_id] = ("close_up", "plain")
        annotated_weights, annotated = training_weights(train, annotations)
        self.assertEqual(annotated["fit_images"], 800)
        self.assertTrue((annotated_weights > 0).all())
        self.assertEqual(annotated["target_stratum_shares"]["close_up/plain"], 0)
        self.assertAlmostEqual(annotated["matched_strata_weight_share"], 799 / 800)

    def test_orientation_transparency_and_content_preserving_resize(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            jpeg = root / "rotated.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (60, 20), "red").save(jpeg, exif=exif)
            png = root / "transparent.png"
            Image.new("RGBA", (60, 20), (255, 0, 0, 0)).save(png)
            oriented = image_views(jpeg, ("lossless",))["lossless"]
            self.assertEqual(oriented.getpixel((0, 112)), PADDING)
            self.assertGreater(oriented.getpixel((112, 0))[0], 240)
            for view in image_views(png, VALIDATION_VIEWS).values():
                self.assertEqual(view.mode, "RGB")
                self.assertEqual(view.size, (224, 224))
                self.assertEqual(view.getpixel((112, 112)), (255, 255, 255))

            pattern = np.indices((96, 96)).sum(axis=0) % 2
            colors = np.array([[250, 20, 20], [20, 20, 250]], dtype=np.uint8)
            Image.fromarray(colors[pattern]).save(png)
            views = image_views(png, ("canonical", "jpeg_history"))
            self.assertFalse(np.array_equal(views["canonical"], views["jpeg_history"]))

    def test_training_and_prediction_entry_points(self):
        import torch

        # Exercise the visual encoder interface without downloading pretrained weights.
        visual = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())

        def transform(image):
            return torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255

        fake_clip = SimpleNamespace(load=lambda *args, **kwargs: (SimpleNamespace(visual=visual), transform))
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {"clip": fake_clip}):
            root = Path(directory)
            manifest, split, output = root / "manifest.csv", root / "split.csv", root / "out"
            rows, assignments = [], []
            for index, (partition, category, color, suffix) in enumerate([
                ("train", "real", "red", "jpg"),
                ("train", "inpainting", "green", "png"),
                ("train", "text2image", "blue", "png"),
                ("validation", "real", "orange", "jpg"),
                ("validation", "inpainting", "teal", "png"),
                ("validation", "text2image", "navy", "png"),
            ]):
                sample_id = str(index)
                path = root / f"{sample_id}.{suffix}"
                Image.new("RGB", (64, 64), color).save(path)
                rows.append(dict(sample_id=sample_id, path=path.name, category=category,
                                 label=int(category != "real"), sha256=sha256(path), source_id=sample_id,
                                 group_id=sample_id, width=64, height=64, format="PNG" if suffix == "png" else "JPEG"))
                assignments.append(dict(sample_id=sample_id, split=partition, leakage_group=sample_id))
            write_csv(manifest, rows, list(rows[0]))
            write_csv(split, assignments, list(assignments[0]))
            write_json(split.with_suffix(".json"), dict(status="official", provenance_confirmed=True,
                                                      manifest_sha256=sha256(manifest), split_sha256=sha256(split)))
            with patch.object(sys, "argv", ["clip_baseline", "train", "--root", str(root),
                                          "--manifest", str(manifest), "--split", str(split), "--output", str(output),
                                          "--device", "cpu", "--batch-size", "2"]), redirect_stdout(StringIO()):
                main()
            predictions = read_csv(output / "predictions.csv")
            self.assertEqual([row["sample_id"] for row in predictions], ["3", "4", "5"])
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))["validation"]
            self.assertIsNone(metrics["by_original_format"]["JPEG"]["balanced_accuracy"])
            self.assertEqual(set(metrics["paired_stress_tests"]), {"jpeg70", "lossless", "center_crop", "jpeg_history"})
            self.assertEqual(metrics["paired_stress_tests"]["jpeg_history"]["by_original_format"]["PNG"]["ai_count"], 2)
            with patch.object(sys, "argv", ["clip_baseline", "predict", "--model", str(output / "model.json"),
                                          "--device", "cpu", "--image", str(root / "3.jpg")]), redirect_stdout(StringIO()) as stdout:
                main()
            predicted = json.loads(stdout.getvalue())
            self.assertAlmostEqual(predicted["ai_score"], float(predictions[0]["canonical_ai_score"]))
            self.assertEqual(predicted["label"], int(predictions[0]["canonical_prediction"]))
