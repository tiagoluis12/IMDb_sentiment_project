from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

@dataclass(slots=True)
class RepresentationOutput:
    """
    Standard container for representation results.

    train_features / test_features / unsup_features:
        These may be sparse matrices or dense arrays, depending on the
        representation strategy.

    feature_names:
        For sparse methods like TF-IDF or BoW, this can store vocabulary terms.
        For dense embeddings, this will usually be None.
    """
    name: str
    train_features: Any
    test_features: Any
    unsup_features: Optional[Any]
    feature_names: Optional[list[str]] = None