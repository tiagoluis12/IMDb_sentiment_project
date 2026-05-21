from __future__ import annotations

import math

from tabulate import tabulate

from evaluation.classification_result import ClassificationResult


def _format_metric(value: float) -> str:
    if math.isnan(value):
        return "N/A"
    return f"{value:.4f}"


def build_results_table(
    results: list[ClassificationResult],
    sort_by: str = "test_accuracy",
    descending: bool = True,
) -> str:
    """
    Build a formatted comparison table.
    """
    sorted_results = sorted(
        results,
        key=lambda r: getattr(r, sort_by),
        reverse=descending,
    )

    rows = []

    for result in sorted_results:
        rows.append(
            [
                result.representation_name,
                result.classifier_name,
                f"{result.train_accuracy:.4f}",
                f"{result.test_accuracy:.4f}",
                f"{result.overall_accuracy:.4f}",
                f"{result.train_error:.4f}",
                f"{result.test_error:.4f}",
                f"{result.f1_score:.4f}",
                _format_metric(result.auc_roc),
                f"{result.representation_time_seconds:.2f}" if result.representation_time_seconds is not None else "N/A",
                f"{result.training_time_seconds:.2f}",
                f"{result.inference_time_seconds:.2f}",
                f"{result.total_pipeline_time_seconds:.2f}" if result.total_pipeline_time_seconds is not None else "N/A",
            ]
        )

    headers = [
        "Representation",
        "Classifier",
        "Train Acc",
        "Test Acc",
        "Overall Acc",
        "Train Err",
        "Test Err",
        "F1",
        "AUC ROC",
        "Rep Time(s)",
        "Train Time(s)",
        "Infer Time(s)",
        "Total Time(s)"
    ]

    return tabulate(rows, headers=headers, tablefmt="github")
