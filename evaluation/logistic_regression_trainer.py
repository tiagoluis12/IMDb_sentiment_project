from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from evaluation.classification_result import ClassificationResult
from representations.base import RepresentationOutput

CLASSIFIER_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "mlp": "MLP",
}

SUPPORTED_CLASSIFIERS = tuple(CLASSIFIER_LABELS.keys())


@dataclass(frozen=True)
class ClassifierConfig:
    """
    Configuration for the supported classifiers.
    """
    classifier_type: str = "logistic_regression"
    random_state: int = 42

    logistic_solver: str = "saga"
    logistic_c: float = 1.0
    logistic_max_iter: int = 1000

    svm_c: float = 1.0
    svm_max_iter: int = 5000

    mlp_hidden_layer_sizes: tuple[int, ...] = (128,)
    mlp_activation: str = "relu"
    mlp_alpha: float = 0.0001
    mlp_learning_rate_init: float = 0.001
    mlp_max_iter: int = 30
    mlp_early_stopping: bool = True

    @property
    def classifier_name(self) -> str:
        return CLASSIFIER_LABELS[self.classifier_type]

    def validate(self) -> None:
        if self.classifier_type not in CLASSIFIER_LABELS:
            raise ValueError(f"Unsupported classifier type: {self.classifier_type}")

        if self.classifier_type == "logistic_regression":
            valid_solvers = {
                "lbfgs",
                "liblinear",
                "newton-cg",
                "newton-cholesky",
                "sag",
                "saga",
            }
            if self.logistic_solver not in valid_solvers:
                raise ValueError(
                    f"Invalid logistic solver: {self.logistic_solver}. "
                    f"Choose one of: {', '.join(sorted(valid_solvers))}"
                )
            if self.logistic_c <= 0:
                raise ValueError("Logistic regression C must be > 0.")
            if self.logistic_max_iter <= 0:
                raise ValueError("Logistic regression max_iter must be > 0.")

        if self.classifier_type == "linear_svm":
            if self.svm_c <= 0:
                raise ValueError("Linear SVM C must be > 0.")
            if self.svm_max_iter <= 0:
                raise ValueError("Linear SVM max_iter must be > 0.")

        if self.classifier_type == "mlp":
            valid_activations = {"identity", "logistic", "tanh", "relu"}
            if self.mlp_activation not in valid_activations:
                raise ValueError(
                    f"Invalid MLP activation: {self.mlp_activation}. "
                    f"Choose one of: {', '.join(sorted(valid_activations))}"
                )
            if not self.mlp_hidden_layer_sizes or any(size <= 0 for size in self.mlp_hidden_layer_sizes):
                raise ValueError("MLP hidden layer sizes must be positive integers.")
            if self.mlp_alpha < 0:
                raise ValueError("MLP alpha must be >= 0.")
            if self.mlp_learning_rate_init <= 0:
                raise ValueError("MLP learning_rate_init must be > 0.")
            if self.mlp_max_iter <= 0:
                raise ValueError("MLP max_iter must be > 0.")

    def active_parameters(self) -> list[tuple[str, str]]:
        if self.classifier_type == "logistic_regression":
            return [
                ("solver", self.logistic_solver),
                ("C", f"{self.logistic_c}"),
                ("max_iter", f"{self.logistic_max_iter}"),
                ("random_state", f"{self.random_state}"),
            ]

        if self.classifier_type == "linear_svm":
            return [
                ("C", f"{self.svm_c}"),
                ("max_iter", f"{self.svm_max_iter}"),
                ("random_state", f"{self.random_state}"),
            ]

        return [
            ("hidden_layer_sizes", ", ".join(str(size) for size in self.mlp_hidden_layer_sizes)),
            ("activation", self.mlp_activation),
            ("alpha", f"{self.mlp_alpha}"),
            ("learning_rate_init", f"{self.mlp_learning_rate_init}"),
            ("max_iter", f"{self.mlp_max_iter}"),
            ("early_stopping", str(self.mlp_early_stopping)),
            ("random_state", f"{self.random_state}"),
        ]

@dataclass(slots=True)
class TrainedModelBundle:
    """
    Holds the trained classifier plus its evaluation result.
    """
    model: Any
    result: ClassificationResult
    config: ClassifierConfig

class ClassifierTrainer:
    """
    Train and evaluate a configured classifier on a given representation.
    """
    def __init__(self, config: ClassifierConfig) -> None:
        self.config = config
        self.config.validate()

    def _build_model(self):
        if self.config.classifier_type == "logistic_regression":
            return LogisticRegression(
                solver=self.config.logistic_solver,
                C=self.config.logistic_c,
                max_iter=self.config.logistic_max_iter,
                random_state=self.config.random_state,
            )

        if self.config.classifier_type == "linear_svm":
            return LinearSVC(
                C=self.config.svm_c,
                max_iter=self.config.svm_max_iter,
                random_state=self.config.random_state,
                dual="auto",
            )

        return MLPClassifier(
            hidden_layer_sizes=self.config.mlp_hidden_layer_sizes,
            activation=self.config.mlp_activation,
            alpha=self.config.mlp_alpha,
            learning_rate_init=self.config.mlp_learning_rate_init,
            max_iter=self.config.mlp_max_iter,
            early_stopping=self.config.mlp_early_stopping,
            random_state=self.config.random_state,
        )

    @staticmethod
    def _score_outputs(model: Any, features):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(features)[:, 1]

        if hasattr(model, "decision_function"):
            return model.decision_function(features)

        return None

    def train_and_evaluate(
            self,
            representation_output: RepresentationOutput,
            y_train: list[int],
            y_test: list[int],
    ) -> TrainedModelBundle:
        """
        Fit logistic regression on the training split and evaluate on train/test.
        """
        X_train = representation_output.train_features
        X_test = representation_output.test_features

        model = self._build_model()

        train_start = perf_counter()
        model.fit(X_train, y_train)
        training_time = perf_counter() - train_start

        infer_start = perf_counter()

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        y_test_scores = self._score_outputs(model, X_test)

        inference_time = perf_counter() - infer_start

        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        if y_test_scores is None:
            auc_roc = float("nan")
        else:
            auc_roc = float(roc_auc_score(y_test, y_test_scores))

        result = ClassificationResult(
            representation_name=representation_output.name,
            classifier_name=self.config.classifier_name,
            train_accuracy=float(train_accuracy),
            test_accuracy=float(test_accuracy),
            overall_accuracy=float(test_accuracy),
            train_error=float(1.0 - train_accuracy),
            test_error=float(1.0 - test_accuracy),
            f1_score=float(f1_score(y_test, y_test_pred, average="binary", pos_label=1)),
            auc_roc=auc_roc,
            training_time_seconds=float(training_time),
            inference_time_seconds=float(inference_time),
            confusion_matrix=confusion_matrix(y_test, y_test_pred).tolist(),
        )

        return TrainedModelBundle(model=model, result=result, config=self.config)


LogisticRegressionConfig = ClassifierConfig
LogisticRegressionTrainer = ClassifierTrainer
