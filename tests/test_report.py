import json
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from artwork_classifier.report import verify_results


class ReportTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_recorded_results_recompute(self):
        metrics = verify_results(self.root, self.root / "results/baseline_linear_seed42")
        self.assertEqual(metrics["accuracy"], 0.485)
        self.assertEqual(metrics["confusion_matrix"], [[49, 51], [52, 48]])

    def test_altered_metrics_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = self.root / "results/baseline_linear_seed42"
            for name in ("model.config.json", "model.predictions.csv", "model.metrics.json"):
                copyfile(source / name, directory / name)
            path = directory / "model.metrics.json"
            report = json.loads(path.read_text())
            report["metrics"]["accuracy"] = 1.0
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Recomputed metrics"):
                verify_results(self.root, directory)
