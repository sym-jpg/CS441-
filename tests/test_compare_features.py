import unittest

from artwork_classifier.compare_features import (
    feature_pipeline,
    preserved_folds,
    validate_pixel_baseline_reference,
)


class FeatureComparisonTests(unittest.TestCase):
    def test_transform_is_inside_pipeline_and_resnet_has_no_pca(self):
        pixel = feature_pipeline("pixel_rbf", 1, 0.001)
        self.assertEqual(pixel["pca"].n_components, 50)
        self.assertEqual(pixel["svm"].kernel, "rbf")
        for family in ("resnet_linear", "resnet_rbf"):
            pipeline = feature_pipeline(family, 1)
            self.assertIn("scaler", pipeline.named_steps)
            self.assertNotIn("pca", pipeline.named_steps)

    def test_archived_source_leakage_is_rejected(self):
        rows = [{"sample_id": str(i), "source_id": str(i), "group_id": str(i), "sha256": str(i)} for i in range(800)]
        assignments = [{"sample_id": str(i), "source_id": str(i), "heldout_fold": str(i % 5 + 1)} for i in range(800)]
        self.assertEqual(len(preserved_folds(rows, assignments)), 5)
        rows[1]["source_id"] = rows[0]["source_id"]
        assignments[1]["source_id"] = assignments[0]["source_id"]
        with self.assertRaisesRegex(ValueError, "Cross-fold leakage"):
            preserved_folds(rows, assignments)

    def test_baseline_reference_allows_small_numerical_variance(self):
        actual = {"mean_accuracy": 0.51625, "mean_balanced_accuracy": 0.51625, "mean_f1": 0.493}
        archived = {"mean_cv_accuracy": "0.51375", "mean_cv_balanced_accuracy": "0.51375", "mean_cv_f1": "0.490"}
        validate_pixel_baseline_reference(actual, archived)

        actual["mean_f1"] = 0.51
        with self.assertRaisesRegex(ValueError, "differs from the archived reference"):
            validate_pixel_baseline_reference(actual, archived)
