from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput

@dataclass(frozen=True)
class BinaryBoWConfig:

    max_features: Optional[int] = 30000
    min_df: int = 2
    max_df: float = 0.95
    ngram_range: tuple[int, int] = (1, 2)

class BinaryBoWRepresentation:

    def transform_new_texts(
            self,
            normalized_texts: list[str],
            tokenized_texts: list[list[str]],
    ):
        """
        Transform new normalized documents using the fitted binary BoW vectorizer.
        """
        if not hasattr(self.vectorizer, "vocabulary_"):
            raise RuntimeError("Binary BoW vectorizer has not been fitted yet.")
        return self.vectorizer.transform(normalized_texts)

    def __init__(self, config: BinaryBoWConfig) -> None:
        self.config = config
        self.vectorizer = CountVectorizer(
            max_features=config.max_features,
            min_df=config.min_df,
            max_df=config.max_df,
            ngram_range=config.ngram_range,
            binary=True,
            lowercase=False,
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
        )

    def fit_transform(self, dataset: PreparedDataset) -> RepresentationOutput:

        train_features = self.vectorizer.fit_transform(dataset.normalized_train)
        test_features = self.vectorizer.transform(dataset.normalized_test)
        if dataset.normalized_unsup:
            unsup_features = self.vectorizer.transform(dataset.normalized_unsup)
        else:
            unsup_features = csr_matrix(
                (0, train_features.shape[1]),
                dtype=train_features.dtype,
            )

        feature_names = self.vectorizer.get_feature_names_out().tolist()

        return RepresentationOutput(
            name="Binary BoW",
            train_features=train_features,
            test_features=test_features,
            unsup_features=unsup_features,
            feature_names=feature_names,
        )
