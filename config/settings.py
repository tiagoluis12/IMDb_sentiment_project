from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    raw_data_dir: Path
    imdb_dir: Path
    results_dir: Path
    random_seed: int = 42


def get_settings() -> Settings:
    """
    Build all important project paths in one place.

    Why this is useful:
    - avoids hardcoding paths all over the project
    - makes the code easier to move to another machine
    - keeps configuration separate from business logic
    """


    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    raw_data_dir = data_dir / "raw"
    imdb_dir = raw_data_dir / "aclImdb"
    results_dir = project_root / "results"

    return Settings(
        project_root=project_root,
        data_dir=data_dir,
        raw_data_dir=raw_data_dir,
        imdb_dir=imdb_dir,
        results_dir=results_dir,
    )
