from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput
from representations.optional_dependencies import require_word2vec_support

@dataclass(frozen=True)
class MeanWord2VecConfig:
    """
    Configuration for training and pooling Word2Vec embeddings.
    """
    vector_size: int = 200
    window: int = 5
    min_count: int = 2
    sg: int = 1         # 1 = skip-gram, 0 = CBOW
    epochs: int = 10
    workers: int = 1    # use 1 for better reproducibility
    seed: int = 42

class MeanWord2VecRepresentation:
        """
        Train Word2Vec on tokenized train + unlabeled data, then represent each
        document by the mean of its token embeddings.
        """

        def transform_new_texts(
                self,
                normalized_texts: list[str],
                tokenized_texts: list[list[str]],
        ) -> np.ndarray:
            """
            Transform new tokenized documents using the fitted Word2Vec model.
            """
            if self.model is None:
                raise RuntimeError("Word2Vec model has not been trained yet.")
            return self._transform_documents(tokenized_texts)

        def __init__(self, config: MeanWord2VecConfig) -> None:
            self.config = config
            self.model: Any | None = None

        def fit_transform(self, dataset: PreparedDataset) -> RepresentationOutput:
            """
            Train embeddings on train + unsupervised data only, then transform
            train/test/unsup documents into dense document vectors.
            """
            word2vec_class = require_word2vec_support()
            training_corpus = dataset.tokenized_train + dataset.tokenized_unsup

            self.model = word2vec_class(
                sentences=training_corpus,
                vector_size=self.config.vector_size,
                window=self.config.window,
                min_count=self.config.min_count,
                sg=self.config.sg,
                epochs=self.config.epochs,
                workers=self.config.workers,
                seed=self.config.seed,
            )

            train_features = self._transform_documents(dataset.tokenized_train)
            test_features = self._transform_documents(dataset.tokenized_test)
            unsup_features = self._transform_documents(dataset.tokenized_unsup)

            return RepresentationOutput(
                name="Mean-pooled Word2Vec",
                train_features=train_features,
                test_features=test_features,
                unsup_features=unsup_features,
                feature_names=None,
            )

        def _transform_documents(self, documents: list[list[str]]) -> np.ndarray:
            """
            Convert a list of tokenized documents into a dense 2D matrix:
                shape = (num_documents, vector_size)
            """
            if self.model is None:
                raise RuntimeError("Word2Vec model has not been trained yet.")

            matrix = np.zeros((len(documents), self.config.vector_size), dtype=np.float32)

            for i, tokens in enumerate(documents):
                matrix[i] = self._mean_pool(tokens)

            return matrix

        def _mean_pool(self, tokens: list[str]) -> np.ndarray:
            """
            Average the vectors of all in-vocabulary tokens in the document.

            If no tokens are in vocabulary, return a zero vector.
            """
            if self.model is None:
                raise RuntimeError("Word2Vec model has not been trained yet.")

            vectors = [
                self.model.wv[token]
                for token in tokens
                if token in self.model.wv
            ]

            if not vectors:
                return np.zeros(self.config.vector_size, dtype=np.float32)

            return np.mean(vectors, axis=0).astype(np.float32)
