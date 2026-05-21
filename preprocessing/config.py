from dataclasses import dataclass


@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Configuration for text preprocessing.

    These settings are intentionally explicit so that:
    1. your pipeline is reproducible
    2. preprocessing choices are easy to justify in the README
    3. later representation modules can reuse the same logic
    """

    lowercase: bool = True
    remove_html: bool = True
    normalize_whitespace: bool = True
    remove_non_word_punctuation: bool = True
    keep_contractions: bool = True
    remove_stopwords: bool = False
    use_lemmatization: bool = False
