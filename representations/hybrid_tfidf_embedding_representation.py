from __future__ import annotations

from dataclasses import dataclass, field

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput
from representations.mean_word2vec_representation import (
    MeanWord2VecConfig,
    MeanWord2VecRepresentation,
)
from representations.tfidf_representation import (
    TfidfConfig,
    TfidfRepresentation,
)

@dataclass(frozen=True)
class HybridTfidfEmbeddingConfig:
    """
    Configuration for the hybrid representation:
    TF-IDF + mean-pooled Word2Vec.
    """
    tfidf_config: TfidfConfig = field(default_factory=TfidfConfig)
    embedding_config: MeanWord2VecConfig = field(default_factory=MeanWord2VecConfig)
    normalize_dense_block: bool = True

class HybridTfidfEmbeddingRepresentation:
    """
    Combine a sparse TF-IDF representation with a dense mean-pooled Word2Vec
    representation by concatenating them horizontally.
    """

    def transform_new_texts(
        self,
        normalized_texts: list[str],
        tokenized_texts: list[list[str]],
    ):
        """
        Transform new documents using the fitted TF-IDF block and fitted
        mean-pooled Word2Vec block, then concatenate them.
        """
        tfidf_features = self.tfidf_representation.transform_new_texts(
            normalized_texts,
            tokenized_texts,
        )

        dense_features = self.embedding_representation.transform_new_texts(
            normalized_texts,
            tokenized_texts,
        )

        if self.config.normalize_dense_block:
            dense_features = normalize(dense_features, norm="l2")

        return hstack(
            [tfidf_features, csr_matrix(dense_features)],
            format="csr",
        )

    def __init__(self, config: HybridTfidfEmbeddingConfig) -> None:
        self.config = config
        self.tfidf_representation = TfidfRepresentation(config.tfidf_config)
        self.embedding_representation = MeanWord2VecRepresentation(config.embedding_config)

    def fit_transform(self, dataset: PreparedDataset) -> RepresentationOutput:
        """
        Fit both sub-representations and concatenate the resulting feature blocks.
        """
        tfidf_output = self.tfidf_representation.fit_transform(dataset)
        embedding_output = self.embedding_representation.fit_transform(dataset)

        train_dense = embedding_output.train_features
        test_dense = embedding_output.test_features
        unsup_dense = embedding_output.unsup_features

        if self.config.normalize_dense_block:
            train_dense = normalize(train_dense, norm="l2")
            test_dense = normalize(test_dense, norm="l2")
            if unsup_dense is not None:
                unsup_dense = normalize(unsup_dense, norm="l2")

        train_hybrid = hstack(
            [tfidf_output.train_features, csr_matrix(train_dense)],
            format="csr",
        )

        test_hybrid = hstack(
            [tfidf_output.test_features, csr_matrix(test_dense)],
            format="csr",
        )

        unsup_hybrid = None
        if unsup_dense is not None and tfidf_output.unsup_features is not None:
            unsup_hybrid = hstack(
                [tfidf_output.unsup_features, csr_matrix(unsup_dense)],
                format="csr",
            )

        feature_names = None
        if tfidf_output.feature_names is not None:
            embedding_feature_names = [
                f"emb_{i}" for i in range(train_dense.shape[1])
            ]
            feature_names = tfidf_output.feature_names + embedding_feature_names

        return RepresentationOutput(
            name="Hybrid TF-IDF + Mean-pooled Word2Vec",
            train_features=train_hybrid,
            test_features=test_hybrid,
            unsup_features=unsup_hybrid,
            feature_names=feature_names,
        )
