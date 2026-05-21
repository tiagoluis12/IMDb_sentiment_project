from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from time import perf_counter
from typing import Any

from pathlib import Path

from evaluation.analysis import build_analysis_summary
from evaluation.classification_result import ClassificationResult
from evaluation.experiment_runner import ExperimentFailure, ExperimentRunner
from preprocessing.cleaner import TextCleaner
from preprocessing.config import PreprocessingConfig

from evaluation.result_table import build_results_table
from preprocessing.pipeline import PreparedDataset
from representations.binary_bow_representation import (
    BinaryBoWConfig,
    BinaryBoWRepresentation,
)
from representations.hybrid_tfidf_embedding_representation import (
    HybridTfidfEmbeddingConfig,
    HybridTfidfEmbeddingRepresentation,
)
from representations.mean_word2vec_representation import (
    MeanWord2VecConfig,
    MeanWord2VecRepresentation,
)
from representations.optional_dependencies import get_representation_support
from representations.sbert_representation import SBERTConfig, SBERTRepresentation
from representations.tfidf_representation import TfidfConfig, TfidfRepresentation
from representations.tfidf_weighted_mean_representation import (
    TfidfWeightedMeanConfig,
    TfidfWeightedMeanRepresentation,
)
from evaluation.logistic_regression_trainer import (
    CLASSIFIER_LABELS,
    ClassifierConfig,
    ClassifierTrainer,
    SUPPORTED_CLASSIFIERS,
    TrainedModelBundle,
)


@dataclass(slots=True)
class TrainedSession:
    """
    Stores everything we need after training one representation.
    Keeping the fitted representation instance will help us later in Stage 7.
    """
    session_index: int
    representation_name: str
    representation_instance: Any
    bundle: TrainedModelBundle

    @property
    def display_name(self) -> str:
        return f"{self.representation_name} [{self.bundle.result.classifier_name}]"


@dataclass(slots=True)
class AppState:
    """
    Tracks the current UI state.
    """
    selected_representation: str = "TF-IDF"
    classifier_config: ClassifierConfig = field(
        default_factory=ClassifierConfig
    )
    sessions: list[TrainedSession] = field(default_factory=list)
    latest_session_index: int | None = None
    latest_comparison_results: list[ClassificationResult] = field(default_factory=list)
    latest_analysis_summary: str | None = None
    latest_report_path: Path | None = None


class ConsoleApp:
    """
    Menu-driven console application for the sentiment classification project.
    """

    def __init__(
        self,
        prepared: PreparedDataset,
        preprocessing_config: PreprocessingConfig,
        results_dir: Path,
    ) -> None:
        self.prepared = prepared
        self.preprocessing_config = preprocessing_config
        self.results_dir = results_dir
        self.cleaner = TextCleaner(preprocessing_config)
        self.state = AppState()

    def run(self) -> None:
        """
        Main application loop.
        """
        while True:
            self._print_menu()
            choice = input("Choose an option: ").strip()

            if choice == "1":
                self._select_representation()
            elif choice == "2":
                self._select_classifier()
            elif choice == "3":
                self._show_classifier_config()
            elif choice == "4":
                self._update_classifier_config()
            elif choice == "5":
                self._train_selected_representation()
            elif choice == "6":
                self._run_all_representations()
            elif choice == "7":
                self._view_last_result()
            elif choice == "8":
                self._view_all_results()
            elif choice == "9":
                self._load_text_file_for_live_classification()
            elif choice == "0":
                print("Exiting application.")
                break
            else:
                print("Invalid option. Please choose a valid menu number.")

    def _print_menu(self) -> None:
        print("\n" + "=" * 70)
        print("IMDb Sentiment Classification Console App")
        print("=" * 70)
        print(f"Selected representation : {self.state.selected_representation}")
        print(f"Selected classifier     : {self.state.classifier_config.classifier_name}")
        print(f"Saved trained sessions  : {len(self.state.sessions)}")
        print("-" * 70)
        support_map = self._representation_support_map()
        supported_count = sum(1 for support in support_map.values() if support.available)
        print(f"Available representations: {supported_count}/{len(support_map)}")
        print("1. Select representation")
        print("2. Select classifier")
        print("3. Show classifier configuration")
        print("4. Update classifier configuration")
        print("5. Train selected representation")
        print("6. Run all 6 representations and compare")
        print("7. View latest result")
        print("8. View all saved results")
        print("9. Load text file for live classification")
        print("0. Exit")
        print("=" * 70)

    def _select_representation(self) -> None:
        options = self._representation_options()
        support_map = self._representation_support_map()

        print("\nAvailable representations:")
        for key, name in options.items():
            support = support_map[name]
            if support.available:
                print(f"{key}. {name}")
            else:
                print(f"{key}. {name} [unavailable: {support.reason}]")

        choice = input("Select representation number: ").strip()

        if choice not in options:
            print("Invalid representation choice.")
            return

        selected_name = options[choice]
        support = support_map[selected_name]
        if not support.available:
            print(f"{selected_name} is unavailable: {support.reason}")
            return

        self.state.selected_representation = selected_name
        print(f"Selected representation: {self.state.selected_representation}")

    def _select_classifier(self) -> None:
        options = {str(index): classifier_type for index, classifier_type in enumerate(SUPPORTED_CLASSIFIERS, start=1)}

        print("\nAvailable classifiers:")
        for key, classifier_type in options.items():
            print(f"{key}. {CLASSIFIER_LABELS[classifier_type]}")

        choice = input("Select classifier number: ").strip()
        if choice not in options:
            print("Invalid classifier choice.")
            return

        self.state.classifier_config = replace(
            self.state.classifier_config,
            classifier_type=options[choice],
        )
        print(f"Selected classifier: {self.state.classifier_config.classifier_name}")

    def _show_classifier_config(self) -> None:
        config = self.state.classifier_config
        print("\nCurrent classifier configuration")
        print("-" * 50)
        print(f"Classifier   : {config.classifier_name}")
        for name, value in config.active_parameters():
            print(f"{name:<12} : {value}")

    def _update_classifier_config(self) -> None:
        current = self.state.classifier_config

        print("\nUpdate classifier configuration")
        print("Press Enter to keep the current value.\n")

        try:
            if current.classifier_type == "logistic_regression":
                updated = replace(
                    current,
                    logistic_solver=input(f"Solver [{current.logistic_solver}]: ").strip() or current.logistic_solver,
                    logistic_c=self._read_float("C", current.logistic_c),
                    logistic_max_iter=self._read_int("Max Iter", current.logistic_max_iter),
                    random_state=self._read_int("Random State", current.random_state),
                )
            elif current.classifier_type == "linear_svm":
                updated = replace(
                    current,
                    svm_c=self._read_float("C", current.svm_c),
                    svm_max_iter=self._read_int("Max Iter", current.svm_max_iter),
                    random_state=self._read_int("Random State", current.random_state),
                )
            else:
                hidden_layers_input = input(
                    f"Hidden Layers [{', '.join(str(size) for size in current.mlp_hidden_layer_sizes)}]: "
                ).strip()
                hidden_layers = (
                    self._parse_hidden_layers(hidden_layers_input)
                    if hidden_layers_input
                    else current.mlp_hidden_layer_sizes
                )
                early_stopping_input = input(
                    f"Early Stopping [{self._format_bool(current.mlp_early_stopping)}]: "
                ).strip()
                early_stopping = (
                    self._parse_bool_input(early_stopping_input)
                    if early_stopping_input
                    else current.mlp_early_stopping
                )

                updated = replace(
                    current,
                    mlp_hidden_layer_sizes=hidden_layers,
                    mlp_activation=input(f"Activation [{current.mlp_activation}]: ").strip() or current.mlp_activation,
                    mlp_alpha=self._read_float("Alpha", current.mlp_alpha),
                    mlp_learning_rate_init=self._read_float("Learning Rate Init", current.mlp_learning_rate_init),
                    mlp_max_iter=self._read_int("Max Iter", current.mlp_max_iter),
                    mlp_early_stopping=early_stopping,
                    random_state=self._read_int("Random State", current.random_state),
                )

            updated.validate()
        except ValueError as exc:
            print(f"Invalid configuration: {exc}")
            return

        self.state.classifier_config = updated
        print("Classifier configuration updated.")

    def _train_selected_representation(self) -> None:
        representation_name = self.state.selected_representation
        classifier_name = self.state.classifier_config.classifier_name
        print(f"\nTraining representation: {representation_name}")
        print(f"Classifier: {classifier_name}")

        representation_instance = self._build_representation(representation_name)

        try:
            trainer = ClassifierTrainer(self.state.classifier_config)

            rep_start = perf_counter()
            output = representation_instance.fit_transform(self.prepared)
            representation_time = perf_counter() - rep_start

            bundle = trainer.train_and_evaluate(
                representation_output=output,
                y_train=self.prepared.train_labels,
                y_test=self.prepared.test_labels,
            )
            bundle.result.representation_time_seconds = float(representation_time)
            bundle.result.total_pipeline_time_seconds = float(
                representation_time
                + bundle.result.training_time_seconds
                + bundle.result.inference_time_seconds
            )
        except Exception as exc:
            print(f"Training failed for {representation_name}: {exc}")
            return

        session = self._store_session(
            representation_name=representation_name,
            representation_instance=representation_instance,
            bundle=bundle,
        )

        print("\nTraining complete.")
        self._print_single_result(session)

    def _run_all_representations(self) -> None:
        print("\nRunning all 6 representation strategies...")

        try:
            trainer = ClassifierTrainer(self.state.classifier_config)
        except ValueError as exc:
            print(f"Invalid classifier configuration: {exc}")
            return

        runner = ExperimentRunner(trainer)
        representations = [
            (name, self._build_representation(name))
            for name in self._representation_names()
        ]

        runs, failures = runner.run_all(representations, self.prepared)
        if not runs:
            print("No representation completed successfully.")
            for failure in failures:
                print(f"- {failure.representation_name}: {failure.error_message}")
            return

        for run in runs:
            self._store_session(
                representation_name=run.representation_name,
                representation_instance=run.representation_instance,
                bundle=run.bundle,
            )

        results = runner.extract_results(runs)
        analysis_summary = build_analysis_summary(results)
        report_path = self._save_comparison_report(results, analysis_summary, failures)

        self.state.latest_comparison_results = results
        self.state.latest_analysis_summary = analysis_summary
        self.state.latest_report_path = report_path

        print("\nComparison Table")
        print(build_results_table(results))
        print("\n" + analysis_summary)

        if failures:
            self._print_failures(failures)

        print(f"\nComparison report saved to: {report_path}")

    def _view_last_result(self) -> None:
        if self.state.latest_session_index is None:
            print("No trained sessions found yet.")
            return

        latest_session = self.state.sessions[self.state.latest_session_index]
        self._print_single_result(latest_session)

    def _view_all_results(self) -> None:
        if not self.state.sessions:
            print("No trained sessions found yet.")
            return

        results = [session.bundle.result for session in self.state.sessions]
        print("\n" + build_results_table(results))
        if self.state.latest_analysis_summary:
            print("\n" + self.state.latest_analysis_summary)
        if self.state.latest_report_path is not None:
            print(f"\nLatest saved comparison report: {self.state.latest_report_path}")

    def _load_text_file_for_live_classification(self) -> None:
        """
        Stage 7 live classification:
        - choose a trained session
        - read a .txt file
        - classify each non-empty line
        """
        if not self.state.sessions:
            print("\nNo trained sessions available.")
            print("Train at least one representation before live classification.")
            return

        session = self._select_trained_session()
        if session is None:
            return

        file_path_input = input("Enter the path to a .txt file: ").strip()
        if not file_path_input:
            print("No file path provided.")
            return

        try:
            review_entries = self._read_review_entries(file_path_input)
        except Exception as exc:
            print(f"Failed to read file: {exc}")
            return

        if not review_entries:
            print("The file has no non-empty lines to classify.")
            return

        entry_labels = [entry_label for entry_label, _ in review_entries]
        raw_texts = [text for _, text in review_entries]

        normalized_texts = [self.cleaner.preprocess_document(text) for text in raw_texts]
        tokenized_texts = [doc.split() for doc in normalized_texts]

        try:
            features = session.representation_instance.transform_new_texts(
                normalized_texts=normalized_texts,
                tokenized_texts=tokenized_texts,
            )
        except Exception as exc:
            print(f"Failed to transform text with {session.representation_name}: {exc}")
            return

        model = session.bundle.model

        try:
            predictions = model.predict(features)
        except Exception as exc:
            print(f"Failed to classify text: {exc}")
            return

        probabilities = None
        decision_scores = None
        if hasattr(model, "predict_proba"):
            try:
                probabilities = model.predict_proba(features)[:, 1]
            except Exception:
                probabilities = None
        elif hasattr(model, "decision_function"):
            try:
                decision_scores = model.decision_function(features)
            except Exception:
                decision_scores = None

        print("\n" + "=" * 90)
        print(f"Live Classification Results using: {session.representation_name}")
        print("=" * 90)

        for idx, pred in enumerate(predictions):
            entry_label = entry_labels[idx]
            raw_text = raw_texts[idx]

            label = "positive" if int(pred) == 1 else "negative"

            preview = raw_text[:120]
            if len(raw_text) > 120:
                preview += "..."

            print(entry_label)
            print(f"  Predicted label : {label}")
            if probabilities is not None:
                positive_prob = float(probabilities[idx])
                confidence = positive_prob if label == "positive" else 1.0 - positive_prob
                print(f"  Positive prob   : {positive_prob:.4f}")
                print(f"  Confidence      : {confidence:.4f}")
            elif decision_scores is not None:
                print(f"  Decision score  : {float(decision_scores[idx]):.4f}")
            else:
                print("  Confidence      : N/A")
            print(f"  Text preview    : {preview}")
            print("-" * 90)

    def _select_trained_session(self) -> TrainedSession | None:
        """
        Let the user choose which trained session to use for live classification.
        """
        print("\nAvailable trained sessions:")
        for index, session in enumerate(self.state.sessions, start=1):
            print(f"{index}. {session.display_name}")

        choice = input("Choose a trained session number: ").strip()

        try:
            index = int(choice) - 1
        except ValueError:
            print("Invalid selection.")
            return None

        if index < 0 or index >= len(self.state.sessions):
            print("Selection out of range.")
            return None

        return self.state.sessions[index]

    def _read_review_entries(self, file_path_input: str) -> list[tuple[str, str]]:
        """
        Read a text file and return review entries.

        If the file contains blank-line separated review blocks, each block is
        treated as one review. Otherwise, each non-empty line is treated as one
        review.
        """
        path = Path(file_path_input).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(f"File does not exist: {path}")

        if path.suffix.lower() != ".txt":
            raise ValueError("Please provide a .txt file.")

        raw_text = path.read_text(encoding="utf-8", errors="replace")

        blocks = [
            re.sub(r"\s+", " ", block).strip()
            for block in re.split(r"\n\s*\n+", raw_text)
            if block.strip()
        ]
        if len(blocks) > 1:
            return [
                (f"Review {index}", block)
                for index, block in enumerate(blocks, start=1)
            ]

        lines = raw_text.splitlines()
        output: list[tuple[str, str]] = []
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped:
                output.append((f"Line {i}", stripped))

        return output

    def _print_single_result(self, session: TrainedSession) -> None:
        result = session.bundle.result
        config = session.bundle.config

        print("\n" + "=" * 70)
        print("Classification Result")
        print("=" * 70)
        print(f"Session              : {session.display_name}")
        print(f"Representation      : {result.representation_name}")
        print(f"Classifier          : {result.classifier_name}")
        print("Classifier Config   :")
        for name, value in config.active_parameters():
            print(f"  {name:<16}: {value}")
        print(f"Train Accuracy      : {result.train_accuracy:.4f}")
        print(f"Test Accuracy       : {result.test_accuracy:.4f}")
        print(f"Overall Accuracy    : {result.overall_accuracy:.4f}")
        print(f"Train Error         : {result.train_error:.4f}")
        print(f"Test Error          : {result.test_error:.4f}")
        print(f"F1 Score            : {result.f1_score:.4f}")
        print(f"AUC-ROC             : {self._format_metric(result.auc_roc)}")
        if result.representation_time_seconds is not None:
            print(f"Representation Time : {result.representation_time_seconds:.2f}")
        print(f"Training Time (s)   : {result.training_time_seconds:.2f}")
        print(f"Inference Time (s)  : {result.inference_time_seconds:.2f}")
        if result.total_pipeline_time_seconds is not None:
            print(f"Total Pipeline (s)  : {result.total_pipeline_time_seconds:.2f}")
        print(f"Confusion Matrix    : {result.confusion_matrix}")
        print("=" * 70)

    def _representation_options(self) -> dict[str, str]:
        return {
            "1": "TF-IDF",
            "2": "Binary BoW",
            "3": "Mean-pooled Word2Vec",
            "4": "TF-IDF Weighted Mean Pooling",
            "5": "SBERT",
            "6": "Hybrid TF-IDF + Mean-pooled Word2Vec",
        }

    def _representation_names(self) -> list[str]:
        return list(self._representation_options().values())

    def _build_representation(self, name: str) -> Any:
        tfidf_config = TfidfConfig(
            max_features=30000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )

        bow_config = BinaryBoWConfig(
            max_features=30000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
        )

        mean_w2v_config = MeanWord2VecConfig(
            vector_size=200,
            window=5,
            min_count=2,
            sg=1,
            epochs=10,
            workers=1,
            seed=42,
        )

        weighted_mean_config = TfidfWeightedMeanConfig(
            vector_size=200,
            window=5,
            min_count=2,
            sg=1,
            epochs=10,
            workers=1,
            seed=42,
            tfidf_min_df=2,
            tfidf_max_df=0.95,
            sublinear_tf=True,
        )

        sbert_config = SBERTConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            batch_size=32,
            normalize_embeddings=False,
            device=None,
            show_progress_bar=True,
            local_files_only=False,
        )

        hybrid_config = HybridTfidfEmbeddingConfig(
            tfidf_config=tfidf_config,
            embedding_config=mean_w2v_config,
            normalize_dense_block=True,
        )

        builders = {
            "TF-IDF": lambda: TfidfRepresentation(tfidf_config),
            "Binary BoW": lambda: BinaryBoWRepresentation(bow_config),
            "Mean-pooled Word2Vec": lambda: MeanWord2VecRepresentation(mean_w2v_config),
            "TF-IDF Weighted Mean Pooling": lambda: TfidfWeightedMeanRepresentation(weighted_mean_config),
            "SBERT": lambda: SBERTRepresentation(sbert_config),
            "Hybrid TF-IDF + Mean-pooled Word2Vec": lambda: HybridTfidfEmbeddingRepresentation(hybrid_config),
        }

        if name not in builders:
            raise ValueError(f"Unknown representation: {name}")

        return builders[name]()

    def _representation_support_map(self):
        return {
            name: get_representation_support(name)
            for name in self._representation_names()
        }

    def _store_session(
        self,
        representation_name: str,
        representation_instance: Any,
        bundle: TrainedModelBundle,
    ) -> TrainedSession:
        session = TrainedSession(
            session_index=len(self.state.sessions),
            representation_name=representation_name,
            representation_instance=representation_instance,
            bundle=bundle,
        )
        self.state.sessions.append(session)
        self.state.latest_session_index = len(self.state.sessions) - 1
        return session

    def _save_comparison_report(
        self,
        results: list[ClassificationResult],
        analysis_summary: str,
        failures: list[ExperimentFailure],
    ) -> Path:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.results_dir / f"comparison_{timestamp}.txt"
        latest_path = self.results_dir / "latest_comparison.txt"

        report_lines = [
            "IMDb Sentiment Classification Comparison",
            "=" * 70,
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            "",
            build_results_table(results),
            "",
            analysis_summary,
        ]

        if failures:
            report_lines.extend(["", "Failures"])
            for failure in failures:
                report_lines.append(f"- {failure.representation_name}: {failure.error_message}")

        report_text = "\n".join(report_lines)
        report_path.write_text(report_text, encoding="utf-8")
        latest_path.write_text(report_text, encoding="utf-8")
        return report_path

    def _print_failures(self, failures: list[ExperimentFailure]) -> None:
        print("\nRepresentations with errors")
        print("-" * 70)
        for failure in failures:
            print(f"{failure.representation_name}: {failure.error_message}")

    @staticmethod
    def _read_float(label: str, current_value: float) -> float:
        raw_value = input(f"{label} [{current_value}]: ").strip()
        return float(raw_value) if raw_value else current_value

    @staticmethod
    def _read_int(label: str, current_value: int) -> int:
        raw_value = input(f"{label} [{current_value}]: ").strip()
        return int(raw_value) if raw_value else current_value

    @staticmethod
    def _parse_hidden_layers(raw_value: str) -> tuple[int, ...]:
        values = tuple(int(part.strip()) for part in raw_value.split(",") if part.strip())
        if not values:
            raise ValueError("Provide at least one hidden layer size.")
        return values

    @staticmethod
    def _parse_bool_input(raw_value: str) -> bool:
        normalized = raw_value.strip().lower()
        if normalized in {"y", "yes", "true", "1"}:
            return True
        if normalized in {"n", "no", "false", "0"}:
            return False
        raise ValueError("Enter yes/no, true/false, or 1/0.")

    @staticmethod
    def _format_bool(value: bool) -> str:
        return "yes" if value else "no"

    @staticmethod
    def _format_metric(value: float) -> str:
        return "N/A" if value != value else f"{value:.4f}"
