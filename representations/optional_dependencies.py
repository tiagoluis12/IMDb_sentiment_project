from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec


class OptionalDependencyError(RuntimeError):
    """Raised when an optional representation dependency is unavailable."""


@dataclass(frozen=True)
class RepresentationSupport:
    name: str
    available: bool
    reason: str | None = None


def require_word2vec_support() -> type:
    """
    Load the optional gensim Word2Vec class lazily.

    gensim does not currently build cleanly on Python 3.14 in this project
    setup, so we fail early with a precise message instead of crashing during
    module import.
    """
    if sys.version_info >= (3, 14):
        raise OptionalDependencyError(
            "Word2Vec representations require Python 3.13 or lower because "
            "gensim is not currently compatible with Python 3.14 in this setup."
        )

    try:
        module = import_module("gensim.models")
    except ImportError as exc:
        raise OptionalDependencyError(
            "Word2Vec representations require the optional `gensim` package. "
            "Install it with `pip install -r requirements.txt` on Python 3.13 "
            "or lower."
        ) from exc

    return getattr(module, "Word2Vec")


def require_sentence_transformer_support() -> type:
    """Load SentenceTransformer lazily so the app can start without it."""
    try:
        module = import_module("sentence_transformers")
    except ImportError as exc:
        raise OptionalDependencyError(
            "SBERT requires the optional `sentence-transformers` package. "
            "Install it with `pip install -r requirements.txt`."
        ) from exc

    return getattr(module, "SentenceTransformer")


def get_representation_support(name: str) -> RepresentationSupport:
    """
    Return whether a representation is expected to be usable in this
    environment without importing the heavy optional modules eagerly.
    """
    if name in {
        "Mean-pooled Word2Vec",
        "TF-IDF Weighted Mean Pooling",
        "Hybrid TF-IDF + Mean-pooled Word2Vec",
    }:
        if sys.version_info >= (3, 14):
            return RepresentationSupport(
                name=name,
                available=False,
                reason="requires Python 3.13 or lower for gensim",
            )
        if find_spec("gensim") is None:
            return RepresentationSupport(
                name=name,
                available=False,
                reason="install optional Word2Vec dependencies",
            )
        return RepresentationSupport(name=name, available=True)

    if name == "SBERT":
        if find_spec("sentence_transformers") is None:
            return RepresentationSupport(
                name=name,
                available=False,
                reason="install optional SBERT dependencies",
            )
        return RepresentationSupport(name=name, available=True)

    return RepresentationSupport(name=name, available=True)
