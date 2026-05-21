from __future__ import annotations

import sys


def _raise_dependency_help(exc: ModuleNotFoundError) -> None:
    missing_name = exc.name or "a required package"
    message = (
        f"Missing dependency: {missing_name}\n"
        "Use the project virtual environment or install the dependencies first.\n"
        "Examples:\n"
        "  pip install -r requirements-core.txt\n"
        "  pip install -r requirements.txt\n"
        "Then run the app with that same interpreter."
    )
    raise SystemExit(message) from exc


def main() -> None:
    try:
        from config.settings import get_settings
        from data.imdb_loader import IMDBLoader
        from preprocessing.config import PreprocessingConfig
        from preprocessing.pipeline import PreprocessingPipeline
        from ui.console_app import ConsoleApp
    except ModuleNotFoundError as exc:
        _raise_dependency_help(exc)

    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11 or newer is required.")

    settings = get_settings()

    print("Loading raw IMDb dataset...")
    loader = IMDBLoader(settings.imdb_dir)
    dataset = loader.load()

    print("Preparing dataset...")
    preprocessing_config = PreprocessingConfig(
        lowercase=True,
        remove_html=True,
        normalize_whitespace=True,
        keep_contractions=True,
        remove_stopwords=True,
        use_lemmatization=False,
    )

    pipeline = PreprocessingPipeline(preprocessing_config)
    prepared = pipeline.run(dataset)

    print("Launching console application...")
    app = ConsoleApp(prepared, preprocessing_config, settings.results_dir)
    app.run()


if __name__ == "__main__":
    main()
