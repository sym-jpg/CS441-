import unittest
from pathlib import Path

from artwork_classifier.dataset import read_csv, split_rows
from artwork_classifier.provenance import match_row, official_index, overlap


class ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.index = official_index(cls.root / "data/provenance/anipro/filelists")

    def test_all_official_ids_are_present(self):
        self.assertEqual(len(self.index), 15000)

    def test_original_id_not_local_index(self):
        match = match_row({"category": "real", "path": "real/0456_0467_399.jpg"}, self.index)
        self.assertEqual(match["source_id"], "anipro:399")
        match = match_row({"category": "inpainting", "path": "inpainting/0002_0002_SD_inpainting_100_exclamation mark.png"}, self.index)
        self.assertEqual(match["source_id"], "anipro:100")

    def test_unknown_or_ambiguous_names_fail(self):
        row = {"category": "real", "path": "real/0001_0001_26.jpg"}
        with self.assertRaisesRegex(ValueError, "got 0"):
            match_row(row, {})
        with self.assertRaisesRegex(ValueError, "got 2"):
            match_row(row, {("real", "26.jpg"): [{}, {}]})
        with self.assertRaisesRegex(ValueError, "prefix"):
            match_row({"category": "real", "path": "real/26.jpg"}, self.index)

    def test_shared_source_overlap_detection(self):
        rows = [{"sample_id": "a", "source_id": "anipro:399"},
                {"sample_id": "b", "source_id": "anipro:399"}]
        assignments = [{"sample_id": "a", "split": "train"}, {"sample_id": "b", "split": "validation"}]
        self.assertEqual(overlap(rows, assignments), ["anipro:399"])
        assignments[1]["split"] = "train"
        self.assertEqual(overlap(rows, assignments), [])

    def test_every_local_image_maps_and_group_split_is_reproducible(self):
        rows = read_csv(self.root / "data/manifests/dataset.csv")
        for row in rows:
            row["source_id"] = match_row(row, self.index)["source_id"]
            row["group_id"] = row["source_id"]
        self.assertEqual(len(rows), 1000)
        first, _ = split_rows(rows)
        self.assertEqual(first, split_rows(rows)[0])
        self.assertEqual(overlap(rows, first), [])
        self.assertEqual(sum(a["split"] == "validation" for a in first), 200)


if __name__ == "__main__":
    unittest.main()
