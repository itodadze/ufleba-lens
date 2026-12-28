"""Repository-local data locations shared by application components."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = Path("data/corpus/annotated.json")
SENTENCES_PATH = Path("data/corpus/sentences.csv")
