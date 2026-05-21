from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from preprocessing.pipeline import PreparedDataset
from representations.base import RepresentationOutput
from representations.optional_dependencies import (
    OptionalDependencyError,
    require_sentence_transformer_support,
)

@dataclass(frozen=True)
class SBERTConfig:
    """
    Configuration for a pretrained SBERT representation.
    """
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize_embeddings: bool = False
    device: Optional[str] = None
    show_progress_bar: bool = True
    local_files_only: bool = False

class SBERTRepresentation:
    """
    Use a pretrained Sentence Transformer model to encode documents into dense
    document-level embeddings.

    Note:
    - This representation does not fit on the IMDb corpus.
    - It only transforms input text using a pretrained model.
    """

    def transform_new_texts(
        self,
        normalized_texts: list[str],
        tokenized_texts: list[list[str]],
    ):
        """
        Encode new documents using the loaded SBERT model.
        """
        if self.model is None:
            raise RuntimeError("SBERT model has not been loaded/fitted yet.")

        return self.model.encode(
            normalized_texts,
            batch_size=self.config.batch_size,
            convert_to_numpy=True,
            show_progress_bar=self.config.show_progress_bar,
            normalize_embeddings=self.config.normalize_embeddings,
        )

    def __init__(self, config: SBERTConfig) -> None:
        self.config = config
        self.model = None

    def _encode(self, texts: list[str]):
        if self.model is None:
            raise RuntimeError("SBERT model has not been loaded/fitted yet.")

        return self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            convert_to_numpy=True,
            show_progress_bar=self.config.show_progress_bar,
            normalize_embeddings=self.config.normalize_embeddings,
        )

    def fit_transform(self, dataset: PreparedDataset) -> RepresentationOutput:
        """
        For interface consistency we keep the method name fit_transform, but
        this representation only loads a pretrained model and encodes text.
        """
        sentence_transformer_class = require_sentence_transformer_support()

        try:
            self.model = sentence_transformer_class(
                self.config.model_name,
                device=self.config.device,
                local_files_only=self.config.local_files_only,
            )
        except Exception as exc:
            raise OptionalDependencyError(
                "SBERT could not load the pretrained model. On a fresh machine, "
                "allow network access so the model can be downloaded, or cache "
                f"`{self.config.model_name}` locally first."
            ) from exc

        train_features = self._encode(dataset.normalized_train)
        test_features = self._encode(dataset.normalized_test)

        return RepresentationOutput(
            name="SBERT",
            train_features=train_features,
            test_features=test_features,
            unsup_features=None,
            feature_names=None,
        )
