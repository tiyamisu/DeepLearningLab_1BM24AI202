import csv
import unittest
from pathlib import Path
import numpy as np
from config import PROCESSED_DIR
from src.data import load_split


class DatasetTests(unittest.TestCase):
    def test_prepared_splits_load_and_keep_valid_lengths(self):
        expected = {"train": (2160, 229), "validation": (540, 220), "test": (300, 115)}
        for name, shape in expected.items():
            split = load_split(PROCESSED_DIR/f"{name}.npz", name)
            self.assertEqual(split.X.shape, (*shape, 13))
            self.assertEqual(set(split.y.tolist()), set(range(10)))
            self.assertTrue(np.array_equal(split.mask.sum(axis=1), split.lengths))

    def test_official_test_is_separate_in_manifest(self):
        with (PROCESSED_DIR/"dataset_manifest.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        sets = {name: {r["filename"] for r in rows if r["split"] == name}
                for name in ("train", "validation", "test")}
        self.assertFalse(sets["train"] & sets["validation"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["validation"] & sets["test"])
        self.assertTrue(all((int(r["recording_index"]) <= 4) == (r["split"] == "test") for r in rows))

    def test_inputs_are_already_normalized(self):
        with np.load(PROCESSED_DIR/"normalization_stats.npz", allow_pickle=False) as stats:
            self.assertEqual(stats["mean"].shape, (13,))
            self.assertEqual(stats["std"].shape, (13,))
        train = load_split(PROCESSED_DIR/"train.npz", "train")
        frames = np.concatenate([train.X[i, :n] for i, n in enumerate(train.lengths)])
        np.testing.assert_allclose(frames.mean(axis=0), 0, atol=2e-5)
        np.testing.assert_allclose(frames.std(axis=0), 1, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
