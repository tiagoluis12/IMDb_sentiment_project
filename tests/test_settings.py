from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from config.settings import get_settings


class SettingsTests(unittest.TestCase):
    def test_settings_are_resolved_from_project_files_not_cwd(self) -> None:
        original_cwd = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                os.chdir(tmp_dir)
                settings = get_settings()
        finally:
            os.chdir(original_cwd)

        expected_root = Path(__file__).resolve().parents[1]
        self.assertEqual(settings.project_root, expected_root)
        self.assertEqual(settings.imdb_dir, expected_root / "data" / "raw" / "aclImdb")
