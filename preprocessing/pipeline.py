from __future__ import annotations

from dataclasses import dataclass

from data.imdb_loader import IMDBDataset
from preprocessing.cleaner import TextCleaner
from preprocessing.config import PreprocessingConfig


@dataclass(slots=True)
class PreparedDataset:
    """
    Stores preprocessed views of the IMDb dataset.

    normalized_*:
        string documents after cleaning/tokenization/joining

    tokenized_*:
        token lists for embedding-based methods
    """
    normalized_train: list[str]
    normalized_test: list[str]
    normalized_unsup: list[str]

    tokenized_train: list[list[str]]
    tokenized_test: list[list[str]]
    tokenized_unsup: list[list[str]]

    train_labels: list[int]
    test_labels: list[int]

class PreprocessingPipeline:
    """
    Converts a raw IMDBDataset into a prepared dataset that can be reused
    by sparse and dense representation modules.
    """

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        self.cleaner = TextCleaner(config)

    def run(self, dataset: IMDBDataset) -> PreparedDataset:
        normalized_train = self.cleaner.preprocess_corpus(dataset.train_texts)
        normalized_test = self.cleaner.preprocess_corpus(dataset.test_texts)
        normalized_unsup = self.cleaner.preprocess_corpus(dataset.unsup_texts)

        tokenized_train = [doc.split() for doc in normalized_train]
        tokenized_test = [doc.split() for doc in normalized_test]
        tokenized_unsup = [doc.split() for doc in normalized_unsup]

        return PreparedDataset(
            normalized_train=normalized_train,
            normalized_test=normalized_test,
            normalized_unsup=normalized_unsup,
            tokenized_train=tokenized_train,
            tokenized_test=tokenized_test,
            tokenized_unsup=tokenized_unsup,
            train_labels=dataset.train_labels,
            test_labels=dataset.test_labels,
        )
