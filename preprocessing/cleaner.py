from __future__ import annotations

import html
import re
from typing import Iterable

from preprocessing.config import PreprocessingConfig

# A small protected set for sentiment tasks.
# If stopword removal is enabled later, these should be kept.

NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "don't",
    "didn't",
    "isn't",
    "wasn't",
    "won't",
    "can't",
}

# A lightweight built-in stopword list.
# We keep this internal so the project does not rely on runtime downloads.
DEFAULT_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "this",
    "these",
    "those",
    "they",
    "them",
    "their",
    "you",
    "your",
    "i",
    "we",
    "our",
    "or",
    "if",
    "then",
    "than",
    "so",
    "because",
    "while",
    "about",
    "into",
    "over",
    "after",
    "before",
    "during",
    "up",
    "down",
    "out",
    "off",
    "again",
    "further",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "only",
    "own",
    "same",
    "too",
    "very",
    "can",
    "just",
    "should",
    "now",
}


class TextCleaner:
    """
    Cleans and tokenizes raw text into a normalized token list.

    Important design rule:
    - This class performs reusable preprocessing only.
    - It does NOT build vocabularies or feature vectors.
    """

    HTML_TAG_RE = re.compile(r"<[^>]+>")
    WHITESPACE_RE = re.compile(r"\s+")
    PUNCT_RE = re.compile(r"[^\w\s']")
    # Keeps alphabetic tokens and contractions like don't, isn't, I've
    TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def clean_text(self, text: str) -> str:
        """
        Apply text-level normalization before tokenization.
        """
        cleaned = text

        if self.config.remove_html:
            cleaned = self._remove_html(cleaned)

        # Decode entities like &amp; and &quot;
        cleaned = html.unescape(cleaned)

        if self.config.lowercase:
            cleaned = cleaned.lower()

        if self.config.remove_non_word_punctuation:
            cleaned = self._remove_non_word_punctuation(cleaned)

        if self.config.normalize_whitespace:
            cleaned = self._normalize_whitespace(cleaned)

        return cleaned.strip()

    def tokenize(self, text: str) -> list[str]:
        """
        Convert cleaned text into tokens.

        We use a regex tokenizer to keep the project reproducible and avoid
        runtime download dependencies for basic tokenization.
        """

        cleaned = self.clean_text(text)

        if self.config.keep_contractions:
            tokens = self.TOKEN_RE.findall(cleaned)
        else:
            tokens = re.findall(r"[a-z]+", cleaned)

        if self.config.remove_stopwords:
            tokens = self._remove_stopwords(tokens)

        if self.config.use_lemmatization:
            tokens = self._lemmatization_stub(tokens)

        return tokens

    def preprocess_document(self, text: str) -> str:
        """
        Return a normalized whitespace-joined token string.

        This is often convenient for scikit-learn vectorizers and for
        downstream embedding training code.
        """
        tokens = self.tokenize(text)
        return " ".join(tokens)

    def preprocess_corpus(self, texts: Iterable[str]) -> list[str]:
        """
        Preprocess a collection of documents into normalized strings.
        """
        return [self.preprocess_document(text) for text in texts]

    def tokenized_corpus(self, texts: Iterable[str]) -> list[list[str]]:
        """
        Preprocess a collection of documents into token lists.
        """
        return [self.tokenize(text) for text in texts]

    def _remove_html(self, text: str) -> str:
        return self.HTML_TAG_RE.sub(" ", text)

    def _normalize_whitespace(self, text: str) -> str:
        return self.WHITESPACE_RE.sub(" ", text)

    def _remove_non_word_punctuation(self, text: str) -> str:
        return self.PUNCT_RE.sub(" ", text)

    def _remove_stopwords(self, tokens: list[str]) -> list[str]:
        protected_stopwords = DEFAULT_STOPWORDS - NEGATION_WORDS
        return [token for token in tokens if token not in protected_stopwords]

    def _lemmatize_stub(self, tokens: list[str]) -> list[str]:
        """
        Stub to preserve architecture without forcing lemmatization now.

        For this project version, leave lemmatization disabled by default.
        """
        return tokens
