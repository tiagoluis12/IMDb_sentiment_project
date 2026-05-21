from __future__ import annotations

import unittest
from unittest.mock import patch

from representations.optional_dependencies import (
    OptionalDependencyError,
    get_representation_support,
    require_sentence_transformer_support,
    require_word2vec_support,
)


class OptionalDependencyTests(unittest.TestCase):
    def test_word2vec_support_fails_fast_on_python_314(self) -> None:
        with patch("representations.optional_dependencies.sys.version_info", new=(3, 14, 0)):
            with self.assertRaises(OptionalDependencyError) as ctx:
                require_word2vec_support()

        self.assertIn("Python 3.13 or lower", str(ctx.exception))

    def test_sentence_transformer_support_reports_missing_package(self) -> None:
        with patch(
            "representations.optional_dependencies.import_module",
            side_effect=ImportError("missing"),
        ):
            with self.assertRaises(OptionalDependencyError) as ctx:
                require_sentence_transformer_support()

        self.assertIn("sentence-transformers", str(ctx.exception))

    def test_support_map_marks_sbert_unavailable_when_package_is_missing(self) -> None:
        with patch("representations.optional_dependencies.find_spec", return_value=None):
            support = get_representation_support("SBERT")

        self.assertFalse(support.available)
        self.assertEqual(support.reason, "install optional SBERT dependencies")
