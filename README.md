# IMDb Sentiment Project
Console-based sentiment classification over the IMDb review dataset with multiple text representations.

This README is a technical report detailing the classification system for the IMDb Large Movie Review
Dataset. This system is console-based. The project's main goal is to compare multiple input
representations. The idea is not to train a single classifier, and for this reason, it was planned to have
six representations, implemented in sparse, dense, and hybrid layers.

## Submission Notes

- The clean submission should include the source code, configuration files, tests, and the IMDb dataset folder at `data/raw/aclImdb`.
- Local IDE metadata, virtual environments, Python cache folders, generated result files, and editable-install metadata are not required and should not be sent.
- Recipients should create their own `.venv` and install dependencies from the requirements files below.

## Recommended Python Versions

- Python `3.13` is the safest choice if you want all six representations.
- Python `3.14+` can run the core project, but `gensim`-based Word2Vec representations are currently unavailable there.

## Setup

### Full setup with all available representations

macOS/Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Core-only setup

Use this if you only need the TF-IDF and Binary BoW workflows:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-core.txt
```

## Running

From the project root:

```bash
python main.py
```

If the project is installed in editable mode, you can also run:

```bash
imdb-sentiment
```

## VS Code

1. Open the project folder.
2. Run `Python: Select Interpreter`.
3. Choose the workspace `.venv`.
4. Use the included `IMDb Console App` launch configuration.

The project now resolves paths from the source tree instead of the active working directory, and the VS Code launch config forces `${workspaceFolder}` as the run directory.

## Optional Representation Notes

- `Mean-pooled Word2Vec`, `TF-IDF Weighted Mean Pooling`, and `Hybrid TF-IDF + Mean-pooled Word2Vec` require `gensim`, which currently means Python `3.13` or lower.
- `SBERT` requires `sentence-transformers`. On a fresh machine it may download the pretrained model the first time you use it.
- If an optional dependency is missing, the app will still start and will mark that representation as unavailable instead of crashing at import time.

## Tests

Run the portability-focused test suite with:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
