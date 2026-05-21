from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from evaluation.classification_result import ClassificationResult
from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput
from evaluation.logistic_regression_trainer import (
    ClassifierTrainer,
    TrainedModelBundle,
)


@dataclass(slots=True)
class ExperimentRun:
    representation_name: str
    representation_instance: Any
    bundle: TrainedModelBundle


@dataclass(slots=True)
class ExperimentFailure:
    representation_name: str
    error_message: str


class ExperimentRunner:
    def __init__(self, trainer: ClassifierTrainer) -> None:
        self.trainer = trainer

    def run_all(
        self,
        representations: list[tuple[str, Any]],
        prepared: PreparedDataset,
    ) -> tuple[list[ExperimentRun], list[ExperimentFailure]]:
        runs: list[ExperimentRun] = []
        failures: list[ExperimentFailure] = []

        for representation_name, representation in representations:
            print(f"\nRunning representation: {representation_name}")

            try:
                rep_start = perf_counter()
                output: RepresentationOutput = representation.fit_transform(prepared)
                representation_time = perf_counter() - rep_start

                bundle = self.trainer.train_and_evaluate(
                    representation_output=output,
                    y_train=prepared.train_labels,
                    y_test=prepared.test_labels,
                )

                bundle.result.representation_time_seconds = float(representation_time)
                bundle.result.total_pipeline_time_seconds = float(
                    representation_time
                    + bundle.result.training_time_seconds
                    + bundle.result.inference_time_seconds
                )

                runs.append(
                    ExperimentRun(
                        representation_name=representation_name,
                        representation_instance=representation,
                        bundle=bundle,
                    )
                )
            except Exception as exc:
                failures.append(
                    ExperimentFailure(
                        representation_name=representation_name,
                        error_message=str(exc),
                    )
                )

        return runs, failures

    @staticmethod
    def extract_results(runs: list[ExperimentRun]) -> list[ClassificationResult]:
        return [run.bundle.result for run in runs]
