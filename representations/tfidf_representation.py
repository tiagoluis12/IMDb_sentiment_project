from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput


@dataclass(frozen=True)
class TfidfConfig:
    """
    Configuration for the TF-IDF representation.

    max_features:
        Maximum vocabulary size. Helps control dimensionality.

    min_df:
        Ignore terms that appear in fewer than this many documents.

    max_df:
        Ignore terms that appear in more than this proportion of documents.

    ngram_range:
        (1, 2) means use unigrams and bigrams.

    sublinear_tf:
        Replace raw term frequency tf with 1 + log(tf).

    norm:
        Vector normalization applied to each document.
    """
    max_features: Optional[int] = 30000
    min_df: int = 2
    max_df: float = 0.95
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    norm: str = "l2"


class TfidfRepresentation:
    """
    Builds a TF-IDF representation from preprocessed text.

    Important design choice:
    We do NOT let scikit-learn perform its own preprocessing or lowercase logic.
    We use the normalized strings from Stage 2 so that the whole pipeline stays
    consistent and easy to explain.
    """

    def transform_new_texts(
            self,
            normalized_texts: list[str],
            tokenized_texts: list[list[str]],
    ):
        """
        Transform new normalized documents using the fitted TF-IDF vectorizer.
        """
        if not hasattr(self.vectorizer, "vocabulary_"):
            raise RuntimeError("TF-IDF vectorizer has not been fitted yet.")
        return self.vectorizer.transform(normalized_texts)

    def __init__(self, config: TfidfConfig) -> None:
        self.config = config
        self.vectorizer = TfidfVectorizer(
            max_features=config.max_features,
            min_df=config.min_df,
            max_df=config.max_df,
            ngram_range=config.ngram_range,
            sublinear_tf=config.sublinear_tf,
            norm=config.norm,
            lowercase=False,
            tokenizer=str.split,     # use our normalized whitespace-tokenized text
            preprocessor=None,
            token_pattern=None,      # required when supplying a custom tokenizer
        )

    def fit_transform(self, dataset: PreparedDataset) -> RepresentationOutput:
        """
        Fit the TF-IDF vocabulary on training data only, then transform train/test/unsup.

        This is critical:
        - Fit on train only
        - Transform test with the fitted train vocabulary
        - Never fit on test
        """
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
            name="TF-IDF",
            train_features=train_features,
            test_features=test_features,
            unsup_features=unsup_features,
            feature_names=feature_names,
        )
