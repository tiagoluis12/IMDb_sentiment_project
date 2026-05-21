from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput
from representations.optional_dependencies import require_word2vec_support

@dataclass(frozen=True)
class TfidfWeightedMeanConfig:
    """
    Configuration for TF-IDF weighted mean pooling.
    """
    vector_size: int = 200
    window: int = 5
    min_count: int = 2
    sg: int = 1
    epochs: int = 10
    workers: int = 1
    seed: int = 42

    tfidf_min_df: int = 2
    tfidf_max_df: float = 0.95
    sublinear_tf: bool = True

class TfidfWeightedMeanRepresentation:
    """
    Train Word2Vec embeddings, compute unigram TF-IDF weights, and pool token
    embeddings using TF-IDF as the weighting factor.
    """

    def transform_new_texts(
        self,
        normalized_texts: list[str],
        tokenized_texts: list[list[str]],
    ) -> np.ndarray:
        """
        Transform new documents using the fitted TF-IDF vectorizer and Word2Vec model.
        """
        if self.w2v_model is None or self.feature_names is None:
            raise RuntimeError("TF-IDF weighted mean representation has not been fitted yet.")

        tfidf_matrix = self.tfidf_vectorizer.transform(normalized_texts)
        return self._weighted_pool_matrix(tfidf_matrix)

    def __init__(self, config: TfidfWeightedMeanConfig) -> None:
        self.config = config
        self.w2v_model: Any | None = None
        self.tfidf_vectorizer = TfidfVectorizer(
            min_df=config.tfidf_min_df,
            max_df=config.tfidf_max_df,
            ngram_range=(1, 1),
            sublinear_tf=config.sublinear_tf,
            norm=None,
            lowercase=False,
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
        )
        self.feature_names: list[str] | None = None

    def fit_transform(self, dataset: PreparedDataset) -> RepresentationOutput:
        """
        Train embeddings on train + unsup, fit TF-IDF on train only,
        then transform all splits into dense pooled vectors.
        """
        word2vec_class = require_word2vec_support()
        training_corpus = dataset.tokenized_train + dataset.tokenized_unsup

        self.w2v_model = word2vec_class(
            sentences=training_corpus,
            vector_size=self.config.vector_size,
            window=self.config.window,
            min_count=self.config.min_count,
            sg=self.config.sg,
            epochs=self.config.epochs,
            workers=self.config.workers,
            seed=self.config.seed,
        )

        train_tfidf = self.tfidf_vectorizer.fit_transform(dataset.normalized_train)
        test_tfidf = self.tfidf_vectorizer.transform(dataset.normalized_test)
        if dataset.normalized_unsup:
            unsup_tfidf = self.tfidf_vectorizer.transform(dataset.normalized_unsup)
        else:
            unsup_tfidf = None

        self.feature_names = self.tfidf_vectorizer.get_feature_names_out().tolist()

        train_features = self._weighted_pool_matrix(train_tfidf)
        test_features = self._weighted_pool_matrix(test_tfidf)
        if unsup_tfidf is None:
            unsup_features = np.zeros((0, self.config.vector_size), dtype=np.float32)
        else:
            unsup_features = self._weighted_pool_matrix(unsup_tfidf)

        return RepresentationOutput(
            name="TF-IDF Weighted Mean Pooling",
            train_features=train_features,
            test_features=test_features,
            unsup_features=unsup_features,
            feature_names=None,
        )

    def _weighted_pool_matrix(self, tfidf_matrix) -> np.ndarray:
        """
        Convert a sparse TF-IDF matrix into dense pooled embedding vectors.
        """
        if self.w2v_model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet")

        output = np.zeros(
            (tfidf_matrix.shape[0], self.config.vector_size),
            dtype=np.float32
        )

        for doc_idx in range(tfidf_matrix.shape[0]):
            row = tfidf_matrix.getrow(doc_idx)

            if row.nnz == 0:
                continue

            pooled_vector = np.zeros(self.config.vector_size, dtype=np.float32)
            total_weight = 0.0

            for term_index, weight in zip(row.indices, row.data):
                token = self.feature_names[term_index]

                if token in self.w2v_model.wv:
                    pooled_vector += weight * self.w2v_model.wv[token]
                    total_weight += weight

            if total_weight > 0:
                output[doc_idx] = pooled_vector / total_weight

        return output
