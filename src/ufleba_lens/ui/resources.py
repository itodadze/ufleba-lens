"""Lazy Streamlit resources and cache invalidation for the demonstration views."""

from pathlib import Path

import streamlit as st

from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.paths import CORPUS_PATH, PROJECT_ROOT
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.embeddings import MODEL_REVISION, E5Embedder
from ufleba_lens.retrieval.evidence import EvidenceIndex, load_quality_config
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.retrieval.vector import VectorIndex
from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.translation.backends.local import (
    MODEL_REVISIONS,
    LocalTranslator,
)


def _file_versions(paths):
    paths = {*paths, Path(__file__), PROJECT_ROOT / "src/ufleba_lens/paths.py"}
    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(set(paths))
        if p.is_file()
    )


def morphology_version(root):
    paths = [
        root / "data/fst/expanded/nouns.csv",
        root / "data/fst/lexical_reviews.json",
    ]
    paths.extend((root / "data/fst/verbs/expanded").glob("*"))
    paths.extend((root / "data/fst/lexical").glob("*"))
    paths.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
    paths.append(root / "src/ufleba_lens/text.py")
    return _file_versions(paths)


@st.cache_resource(
    show_spinner="Loading Georgian morphology; the first load can take about a minute…"
)
def load_analyzer(root, version):
    # Data and engine code participate in the cache key to avoid stale models.
    return MorphologyAnalyzer.from_project(root)


def get_analyzer():
    try:
        return load_analyzer(PROJECT_ROOT, morphology_version(PROJECT_ROOT))
    except (OSError, ValueError) as error:
        st.error(f"Could not load the local morphology resources: {error}")
        st.stop()


def checker_version(root):
    paths = [
        root / CORPUS_PATH,
        root / "data/lexicon/forms.jsonl.gz",
        root / "data/spelling/lexical_reviews.json",
        root / "data/lexicon/grammar.json",
        root / "src/ufleba_lens/lexicon/grammar.py",
    ]
    paths.extend((root / "src/ufleba_lens/spelling").rglob("*.py"))
    return morphology_version(root) + _file_versions(paths)


@st.cache_resource(show_spinner="Loading spelling candidates and context statistics…")
def load_checker(root, version):
    return SpellChecker.from_project(
        root, morphology=load_analyzer(root, morphology_version(root))
    )


def get_checker():
    return load_checker(PROJECT_ROOT, checker_version(PROJECT_ROOT))


def search_version(root):
    paths = [
        root / p
        for p in (
            "data/retrieval/passages.json",
            "data/retrieval/quality_config.json",
            CORPUS_PATH,
            "src/ufleba_lens/corpus.py",
        )
    ]
    paths.extend((root / "src/ufleba_lens/retrieval").glob("*.py"))
    paths.extend((root / "src/ufleba_lens/summarization").glob("*.py"))
    return morphology_version(root) + _file_versions(paths)


@st.cache_resource(show_spinner="Building passage search…")
def load_search(root, version, use_morphology):
    passages = load_passages(
        root / "data/retrieval/passages.json",
        corpus_path=root / CORPUS_PATH,
    )
    morphology = (
        load_analyzer(root, morphology_version(root)) if use_morphology else None
    )
    return BM25Index(passages, tokenizer=SearchTokenizer(morphology))


@st.cache_resource(show_spinner="Loading the local embedding model…")
def load_embedder(root, revision):
    return E5Embedder.from_project(root)


@st.cache_resource(show_spinner="Embedding the source passages…")
def load_vectors(root, version):
    passages = load_passages(
        root / "data/retrieval/passages.json",
        corpus_path=root / CORPUS_PATH,
    )
    return VectorIndex(passages, load_embedder(root, MODEL_REVISION))


@st.cache_resource(show_spinner="Combining keyword and vector rankings…")
def load_hybrid(root, version, use_morphology):
    vector = load_vectors(root, version)
    weight, _ = load_quality_config(root, encoder_metadata=vector.encoder.metadata)
    return HybridIndex(
        load_search(root, version, use_morphology), vector, bm25_weight=weight
    )


@st.cache_resource(show_spinner="Preparing relevance checks…")
def load_checked_search(root, version, use_morphology, method):
    if method == "hybrid":
        index = load_hybrid(root, version, use_morphology)
    elif method == "vector":
        index = load_vectors(root, version)
    elif method == "bm25":
        index = load_search(root, version, use_morphology)
    else:
        raise ValueError("Unknown search method")
    vector = load_vectors(root, version)
    _, policy = load_quality_config(root, encoder_metadata=vector.encoder.metadata)
    return EvidenceIndex(index, load_search(root, version, True), vector, policy)


def get_search(use_morphology, method="bm25"):
    version = search_version(PROJECT_ROOT)
    return load_checked_search(PROJECT_ROOT, version, use_morphology, method)


def qa_version(root):
    return (
        search_version(root)
        + _file_versions([root / "data/qa/vocabulary.json"])
        + _file_versions((root / "src/ufleba_lens/qa").glob("*.py"))
    )


@st.cache_resource(show_spinner="Preparing question interpretation…")
def load_answerer(root, version):
    return Answerer(load_checked_search(root, search_version(root), True, "hybrid"))


def get_answerer():
    return load_answerer(PROJECT_ROOT, qa_version(PROJECT_ROOT))


def fol_version(root):
    paths = [
        root / "data/fol/examples.json",
        root / CORPUS_PATH,
        root / "src/ufleba_lens/text.py",
        root / "src/ufleba_lens/corpus.py",
        root / "src/ufleba_lens/ui/fol.py",
    ]
    paths.extend((root / "src/ufleba_lens/fol").glob("*.py"))
    return _file_versions(paths)


def translation_version(root):
    paths = [
        root / "data/translation/checks.json",
        root / CORPUS_PATH,
        root / "src/ufleba_lens/text.py",
        root / "src/ufleba_lens/corpus.py",
        root / "src/ufleba_lens/fol/grammar.py",
        root / "src/ufleba_lens/ui/translation.py",
    ]
    paths.extend((root / "src/ufleba_lens/translation").rglob("*.py"))
    paths.extend((root / "src/ufleba_lens/morphology/nouns").glob("*.py"))
    return _file_versions(paths)


@st.cache_resource(show_spinner="Preparing local translation…")
def load_translator(root, revision):
    return LocalTranslator.from_project(root)


def get_translator():
    return load_translator(PROJECT_ROOT, MODEL_REVISIONS)
