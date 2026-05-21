from __future__ import annotations

from evaluation.classification_result import ClassificationResult


def generalization_gap(result: ClassificationResult) -> float:
    return result.train_accuracy - result.test_accuracy


def category_of(representation_name: str) -> str:
    if representation_name in {"TF-IDF", "Binary BoW", "BinaryBoW"}:
        return "Sparse"
    if representation_name == "Hybrid TF-IDF + Mean-pooled Word2Vec":
        return "Hybrid"
    return "Dense"


def build_analysis_summary(results: list[ClassificationResult]) -> str:
    if not results:
        return "No results available."

    best_accuracy = max(results, key=lambda r: r.test_accuracy)
    best_f1 = max(results, key=lambda r: r.f1_score)
    best_auc = max(results, key=lambda r: r.auc_roc)
    fastest_classifier_train = min(results, key=lambda r: r.training_time_seconds)

    results_with_total_time = [r for r in results if r.total_pipeline_time_seconds is not None]
    fastest_total_pipeline = (
        min(results_with_total_time, key=lambda r: r.total_pipeline_time_seconds)
        if results_with_total_time else None
    )

    worst_overfit = max(results, key=generalization_gap)
    best_generalization = min(results, key=generalization_gap)

    sparse_results = [r for r in results if category_of(r.representation_name) == "Sparse"]
    dense_results = [r for r in results if category_of(r.representation_name) == "Dense"]
    hybrid_results = [r for r in results if category_of(r.representation_name) == "Hybrid"]

    best_sparse = max(sparse_results, key=lambda r: r.test_accuracy) if sparse_results else None
    best_dense = max(dense_results, key=lambda r: r.test_accuracy) if dense_results else None
    best_hybrid = max(hybrid_results, key=lambda r: r.test_accuracy) if hybrid_results else None

    lines = []
    lines.append("Analysis Summary")
    lines.append("-" * 60)
    lines.append(f"Best by Test Accuracy : {best_accuracy.representation_name} ({best_accuracy.test_accuracy:.4f})")
    lines.append(f"Best by F1 Score      : {best_f1.representation_name} ({best_f1.f1_score:.4f})")
    lines.append(f"Best by AUC-ROC       : {best_auc.representation_name} ({best_auc.auc_roc:.4f})")
    lines.append(f"Fastest Classifier    : {fastest_classifier_train.representation_name} ({fastest_classifier_train.training_time_seconds:.2f}s)")

    if fastest_total_pipeline is not None:
        lines.append(
            f"Fastest Full Pipeline : {fastest_total_pipeline.representation_name} "
            f"({fastest_total_pipeline.total_pipeline_time_seconds:.2f}s)"
        )

    lines.append(
        f"Largest Train-Test Gap: {worst_overfit.representation_name} "
        f"({generalization_gap(worst_overfit):.4f})"
    )
    lines.append(
        f"Smallest Train-Test Gap: {best_generalization.representation_name} "
        f"({generalization_gap(best_generalization):.4f})"
    )

    if best_sparse:
        lines.append(f"Best Sparse Method    : {best_sparse.representation_name} ({best_sparse.test_accuracy:.4f})")
    if best_dense:
        lines.append(f"Best Dense Method     : {best_dense.representation_name} ({best_dense.test_accuracy:.4f})")
    if best_hybrid:
        lines.append(f"Best Hybrid Method    : {best_hybrid.representation_name} ({best_hybrid.test_accuracy:.4f})")

    return "\n".join(lines)