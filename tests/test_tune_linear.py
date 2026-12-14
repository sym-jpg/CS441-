import unittest

from artwork_classifier.tune_linear import best_configuration, make_folds


class LinearTuningTests(unittest.TestCase):
    def test_folds_keep_sources_together_and_are_reproducible(self):
        rows = [{"source_id": f"source-{i // 3}", "category": ["real", "inpainting", "text2image"][i % 3],
                 "sha256": f"hash-{i}", "group_id": f"source-{i // 3}"} for i in range(90)]
        first = make_folds(rows)
        second = make_folds(rows)
        for (fit, heldout), (fit_again, heldout_again) in zip(first, second):
            self.assertEqual(fit.tolist(), fit_again.tolist())
            self.assertEqual(heldout.tolist(), heldout_again.tolist())
            self.assertFalse({rows[i]["source_id"] for i in fit} & {rows[i]["source_id"] for i in heldout})

    def test_selection_uses_balanced_accuracy_with_stable_ties(self):
        rows = [{"components": 50, "C": 0.1, "mean_cv_balanced_accuracy": 0.51, "mean_cv_accuracy": 0.8},
                {"components": 100, "C": 1, "mean_cv_balanced_accuracy": 0.6, "mean_cv_accuracy": 0.5},
                {"components": 200, "C": 10, "mean_cv_balanced_accuracy": 0.6, "mean_cv_accuracy": 0.9}]
        self.assertIs(best_configuration(rows), rows[1])
