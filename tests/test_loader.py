from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from data.imdb_loader import IMDBLoader


class IMDBLoaderTests(unittest.TestCase):
    def test_loader_reads_expected_splits_from_minimal_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            imdb_root = Path(tmp_dir) / "aclImdb"
            for relative_dir in (
                "train/pos",
                "train/neg",
                "train/unsup",
                "test/pos",
                "test/neg",
            ):
                (imdb_root / relative_dir).mkdir(parents=True, exist_ok=True)

            (imdb_root / "train/pos/100_9.txt").write_text("Great movie", encoding="utf-8")
            (imdb_root / "train/neg/200_2.txt").write_text("Bad movie", encoding="utf-8")
            (imdb_root / "train/unsup/300_0.txt").write_text("Neutral movie", encoding="utf-8")
            (imdb_root / "test/pos/400_8.txt").write_text("Nice ending", encoding="utf-8")
            (imdb_root / "test/neg/500_1.txt").write_text("Waste of time", encoding="utf-8")

            dataset = IMDBLoader(imdb_root).load()

        self.assertEqual(len(dataset.train), 2)
        self.assertEqual(len(dataset.test), 2)
        self.assertEqual(len(dataset.unsup), 1)
        self.assertEqual(dataset.train_labels, [0, 1])
        self.assertEqual(dataset.test_labels, [0, 1])

    def test_loader_reports_missing_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            imdb_root = Path(tmp_dir) / "aclImdb"
            (imdb_root / "train/pos").mkdir(parents=True, exist_ok=True)

            with self.assertRaises(FileNotFoundError) as ctx:
                IMDBLoader(imdb_root).load()

        self.assertIn("IMDb dataset structure is incomplete", str(ctx.exception))
