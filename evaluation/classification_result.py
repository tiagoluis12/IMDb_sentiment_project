from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class ClassificationResult:
    """
    Stores the evaluation output for one classifier trained on one representation.
    """
    representation_name: str
    classifier_name: str

    train_accuracy: float
    test_accuracy: float
    overall_accuracy: float

    train_error: float
    test_error: float

    f1_score: float
    auc_roc: float

    training_time_seconds: float
    inference_time_seconds: float

    confusion_matrix: list[list[int]]

    representation_time_seconds: Optional[float] = None
    total_pipeline_time_seconds: Optional[float] = None
