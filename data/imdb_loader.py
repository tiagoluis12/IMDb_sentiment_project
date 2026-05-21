from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class ReviewExample:
    """
    Represents one raw IMDb review file.

    label:
        1 -> positive
        0 -> negative
        None -> unlabeled
    """
    review_id: str
    text: str
    label: Optional[int]
    split: str
    rating: Optional[int] = None


@dataclass(slots=True)
class IMDBDataset:
    """
    Holds all dataset partitions in a structured way.
    """
    train: list[ReviewExample]
    test: list[ReviewExample]
    unsup: list[ReviewExample]

    @property
    def train_texts(self) -> list[str]:
        return [x.text for x in self.train]

    @property
    def train_labels(self) -> list[int]:
        return [x.label for x in self.train if x.label is not None]

    @property
    def test_texts(self) -> list[str]:
        return [x.text for x in self.test]

    @property
    def test_labels(self) -> list[int]:
        return [x.label for x in self.test if x.label is not None]

    @property
    def unsup_texts(self) -> list[str]:
        return [x.text for x in self.unsup]


class IMDBLoader:
    """
    Loads the raw IMDb Large Movie Review Dataset from disk.

    Expected structure:
        aclImdb/
            train/
                pos/
                neg/
                unsup/
            test/
                pos/
                neg/
    """

    def __init__(self, imdb_root: Path) -> None:
        self.imdb_root = imdb_root

    def load(self) -> IMDBDataset:
        """
        Load all dataset partitions and return them in a structured object.
        """
        self._validate_structure()

        train = self._load_labeled_split("train")
        test = self._load_labeled_split("test")
        unsup = self._load_unlabeled_split()

        return IMDBDataset(train=train, test=test, unsup=unsup)

    def _validate_structure(self) -> None:
        """
        Ensure the dataset folders exist before attempting to read files.
        """
        required_dirs = [
            self.imdb_root / "train" / "pos",
            self.imdb_root / "train" / "neg",
            self.imdb_root / "train" / "unsup",
            self.imdb_root / "test" / "pos",
            self.imdb_root / "test" / "neg",
        ]

        missing = [str(path) for path in required_dirs if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "IMDb dataset structure is incomplete.\nMissing directories:\n"
                + "\n".join(missing)
            )

    def _load_labeled_split(self, split_name: str) -> list[ReviewExample]:
        """
        Load train or test labeled examples.
        """
        split_dir = self.imdb_root / split_name

        pos_examples = self._read_review_directory(
            directory=split_dir / "pos",
            label=1,
            split=split_name,
        )

        neg_examples = self._read_review_directory(
            directory=split_dir / "neg",
            label=0,
            split=split_name,
        )

        examples = pos_examples + neg_examples

        # Deterministic ordering is useful for debugging and reproducibility.
        examples.sort(key=lambda x: (x.label if x.label is not None else -1, x.review_id))
        return examples

    def _load_unlabeled_split(self) -> list[ReviewExample]:
        """
        Load unlabeled examples from train/unsup.
        """
        unsup_dir = self.imdb_root / "train" / "unsup"
        examples = self._read_review_directory(
            directory=unsup_dir,
            label=None,
            split="unsup",
        )
        examples.sort(key=lambda x: x.review_id)
        return examples

    def _read_review_directory(
        self,
        directory: Path,
        label: Optional[int],
        split: str,
    ) -> list[ReviewExample]:
        """
        Read all .txt files in a review directory.

        Important:
        This method keeps the text raw.
        No HTML stripping, lowercasing, punctuation handling,
        stopword removal, or tokenization should happen here.
        """
        examples: list[ReviewExample] = []

        for file_path in sorted(directory.glob("*.txt")):
            text = file_path.read_text(encoding="utf-8", errors="replace").strip()
            review_id, rating = self._parse_filename(file_path.stem)

            examples.append(
                ReviewExample(
                    review_id=review_id,
                    text=text,
                    label=label,
                    split=split,
                    rating=rating,
                )
            )

        return examples

    @staticmethod
    def _parse_filename(stem: str) -> tuple[str, Optional[int]]:
        """
        IMDb filenames often look like: 12345_9
        where:
            12345 -> review id
            9     -> rating

        For unlabeled data or unexpected patterns, fall back safely.
        """
        if "_" not in stem:
            return stem, None

        left, right = stem.split("_", 1)

        try:
            rating = int(right)
        except ValueError:
            rating = None

        return left, rating