import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from artwork_classifier.dataset import split_rows, load_partition, write_csv, sha256
from artwork_classifier.evaluation import evaluate
from artwork_classifier.model import make_pipeline, save_model, load_model, predict_image
from artwork_classifier.preprocessing import image_features


class BaselineTests(unittest.TestCase):
    def test_preprocessing_alpha_modes_and_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGBA", (12, 7), (0, 0, 0, 0)).save(path)
            values = image_features(path)
            self.assertEqual(values.shape, (12288,))
            self.assertEqual(values.dtype, np.float32)
            np.testing.assert_array_equal(values, np.ones(12288))
            Image.new("L", (7, 12), 0).save(path)
            np.testing.assert_array_equal(image_features(path), np.zeros(12288))
            Image.new("RGBA", (3, 3), (255, 0, 0, 128)).save(path)
            np.testing.assert_allclose(image_features(path)[:3], [1, 127 / 255, 127 / 255])

    def test_stratification_and_reproducibility(self):
        rows = [dict(sample_id=str(i), category=cat, sha256=str(i))
                for i, cat in enumerate(["real"] * 50 + ["inpainting"] * 25 + ["text2image"] * 25)]
        first, _ = split_rows(rows)
        self.assertEqual(first, split_rows(rows)[0])
        for cat, expected in [("real", 10), ("inpainting", 5), ("text2image", 5)]:
            self.assertEqual(sum(a["split"] == "validation" and r["category"] == cat
                                 for r, a in zip(rows, first)), expected)

    def test_group_links_are_transitive(self):
        rows = [dict(sample_id=str(i), category=["real", "inpainting", "text2image"][i % 3],
                     sha256=str(i), source_id=f"source{i // 3}") for i in range(60)]
        rows[3]["group_id"] = "shared"
        rows[0]["group_id"] = "shared"
        assignments, _ = split_rows(rows)
        self.assertEqual(len({r["split"] for r in assignments[:6]}), 1)

    def test_metrics(self):
        result = evaluate([0, 0, 1, 1], [0, 1, 1, 1], [-1, 0.5, 1, 2],
                          ["real", "real", "inpainting", "text2image"])
        self.assertEqual(result["human_fpr"], 0.5)
        self.assertEqual(result["balanced_accuracy"], 0.75)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["ai_subtypes"]["inpainting"]["recall"], 1)
        self.assertEqual(result["roc_auc"], 1)

    def test_hash_and_partition_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "image.png"
            Image.new("RGB", (2, 2)).save(image)
            manifest, split = root / "manifest.csv", root / "split.csv"
            rows = [dict(sample_id="a", path="image.png", label=0, category="real", sha256=sha256(image))]
            write_csv(manifest, rows, list(rows[0]))
            write_csv(split, [dict(sample_id="a", split="train")], ["sample_id", "split"])
            self.assertEqual(len(load_partition(root, manifest, split, "train")), 1)
            Image.new("RGB", (2, 2), "red").save(image)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_partition(root, manifest, split, "train")

    def test_duplicate_hash_cannot_cross_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, split = root / "manifest.csv", root / "split.csv"
            rows = [dict(sample_id=str(i), path="unused.png", label=0, category="real", sha256="same")
                    for i in range(2)]
            write_csv(manifest, rows, list(rows[0]))
            write_csv(split, [dict(sample_id="0", split="train"), dict(sample_id="1", split="validation")],
                      ["sample_id", "split"])
            with self.assertRaisesRegex(ValueError, "Leakage"):
                load_partition(root, manifest, split, "train")

    def test_training_only_pca_and_save_load_prediction(self):
        rng = np.random.default_rng(42)
        features = rng.random((12, 12288), dtype=np.float32)
        pipeline = make_pipeline(3)
        pipeline.fit(features, [0, 1] * 6)
        np.testing.assert_allclose(pipeline["pca"].mean_, features.mean(axis=0))
        before = pipeline["pca"].mean_.copy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            save_model(path, pipeline, {"image_size": 64})
            loaded = load_model(path)["pipeline"]
            np.testing.assert_array_equal(loaded.predict(features), pipeline.predict(features))
            image = Path(directory) / "image.png"
            Image.new("RGB", (9, 9), "white").save(image)
            self.assertIn(predict_image(path, image)["label"], [0, 1])
            loaded.predict(np.ones((1, 12288), dtype=np.float32))
            np.testing.assert_array_equal(loaded["pca"].mean_, before)

    def test_rbf_configuration(self):
        features = np.random.default_rng(42).random((12, 10))
        pipeline = make_pipeline(3, kernel="rbf", c=2, gamma=0.1)
        pipeline.fit(features, [0, 1] * 6)
        self.assertEqual(pipeline.predict(features[:2]).shape, (2,))
        self.assertEqual(pipeline["svm"].C, 2)


if __name__ == "__main__":
    unittest.main()
