import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from clip_baseline.images import VALIDATION_VIEWS
from test_workflow.evaluate_test import evaluate


class FolderLabelsTests(unittest.TestCase):
    def test_inpainting_is_ai_with_separate_recall(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / "images"
            for folder in ("AI", "Inpainting", "real"):
                directory = inputs / folder
                directory.mkdir(parents=True)
                (directory / "sample.png").touch()
            model = root / "model.joblib"
            model.touch()
            output = root / "scored"
            scores = {view: (np.array([0.7, -0.2, -0.8]), 0.0) for view in VALIDATION_VIEWS}
            with patch("test_workflow.evaluate_test.score_legacy_joblib", return_value=scores):
                report = evaluate(inputs, [{"name": "example", "kind": "legacy_joblib", "path": model}], output)

            with (output / "labels.csv").open(newline="", encoding="utf-8") as stream:
                labels = list(csv.DictReader(stream))
            self.assertEqual(
                [(row["source_folder"], row["true_label"], row["true_class"]) for row in labels],
                [("AI", "1", "AI"), ("inpainting", "1", "AI"), ("real", "0", "real")],
            )
            result = report["models"]["example"]["views"]["canonical"]
            self.assertEqual(result["confusion_matrix_true_rows_predicted_columns_real_ai"], [[1, 0], [1, 1]])
            self.assertEqual(result["by_source_folder"]["inpainting"]["ai_recall"], 0.0)
            self.assertEqual(result["by_source_folder"]["AI"]["ai_recall"], 1.0)
            self.assertEqual(result["by_source_folder"]["real"]["real_false_positive_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
