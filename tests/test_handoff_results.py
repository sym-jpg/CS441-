import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from artwork_classifier.dataset import read_csv
from artwork_classifier.report import verify_results


class HandoffResultsTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_published_validation_predictions_reproduce_metrics(self):
        for folder, accuracy in [("baseline_linear_seed42", 0.485),
                                 ("selected_rbf_validation_seed42/pixel_rbf", 0.58),
                                 ("selected_rbf_validation_seed42/resnet_rbf", 0.71)]:
            with self.subTest(folder=folder):
                metrics = verify_results(self.root, self.root / "results" / folder)
                self.assertEqual(metrics["accuracy"], accuracy)

    def test_cv_summaries_match_all_110_folds(self):
        directory = self.root / "results/rbf_resnet_cv_seed42"
        summaries, folds = read_csv(directory / "cv_results.csv"), read_csv(directory / "cv_fold_scores.csv")
        self.assertEqual(len(summaries), 22)
        self.assertEqual(len(folds), 110)
        for row in summaries:
            subset = [r for r in folds if all(r[key] == row[key] for key in ("family", "C", "gamma"))]
            self.assertEqual(len(subset), 5)
            for metric in ("accuracy", "balanced_accuracy", "f1", "roc_auc", "human_fpr"):
                values = [float(r[metric]) for r in subset]
                self.assertAlmostEqual(float(row["mean_" + metric]), np.mean(values), places=12)
                self.assertAlmostEqual(float(row["std_" + metric]), np.std(values), places=12)

    def test_sampled_content_verification_has_only_15_images(self):
        directory = self.root / "results/provenance_content_sample_seed42"
        records = json.loads((directory / "comparison.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(len(records), 15)
        self.assertEqual(Counter(r["category"] for r in records), {"real": 5, "inpainting": 5, "text2image": 5})
        for row in records:
            self.assertEqual(row["revision"], "6741e22575b54f951881161506c48cb3665135d5")
            self.assertEqual(row["local_sha256"], row["official_sha256"])
            self.assertTrue(row["decoded_rgb_equal"])
            self.assertEqual(row["local_dimensions"], row["official_dimensions"])

    def test_archived_folds_cover_training_partition_only(self):
        directory = self.root / "results/experiment_archive/linear_cv_seed42"
        folds = read_csv(directory / "cv_assignments.csv")
        split = read_csv(self.root / "data/splits/official_seed42.csv")
        self.assertEqual(len(folds), 800)
        self.assertEqual({r["sample_id"] for r in folds}, {r["sample_id"] for r in split if r["split"] == "train"})
        self.assertEqual(len(read_csv(directory / "cv_results.csv")), 9)

    def test_reproduction_help_exposes_safe_output_options(self):
        cases = [("tune_linear", "--output-dir"), ("compare_features", "--output-dir"),
                 ("refit_selected_rbf", "--cv-results"), ("extract_resnet", "--expected-count")]
        for module, option in cases:
            result = subprocess.run([sys.executable, "-m", "artwork_classifier." + module, "--help"],
                                    cwd=self.root, capture_output=True, text=True, check=True)
            self.assertIn(option, result.stdout)
