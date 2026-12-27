"""Small Streamlit view over the same morphology API used by Python callers."""

import json
from pathlib import Path

import streamlit as st

from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.nouns.fst import CASES, NUMBERS
from ufleba_lens.morphology.verbs.fst import SCREEVES
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.embeddings import MODEL_REVISION, E5Embedder
from ufleba_lens.retrieval.evidence import EvidenceIndex, load_quality_config
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.retrieval.vector import VectorIndex
from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.ui.fol import fol_view
from ufleba_lens.ui.qa import qa_view
from ufleba_lens.ui.retrieval import search_view
from ufleba_lens.ui.semantics import semantics_view
from ufleba_lens.ui.spelling import spelling_view
from ufleba_lens.ui.translation import translation_view

ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEMMAS = {
    "verb": "მიღება",
    "noun": "ნივთი",
    "adjective": "კარგი",
    "pronoun": "მე",
    "numeral": "ორი",
    "proper_noun": "თბილისი",
}


def resource_version(root):
    paths = [
        root / "data/fst/expanded/nouns.csv",
        root / "data/fst/lexical_reviews.json",
    ]
    paths.extend((root / "data/fst/verbs/expanded").glob("*"))
    paths.extend((root / "data/fst/lexical").glob("*"))
    paths.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
    paths.append(root / "src/ufleba_lens/text.py")
    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(paths)
        if p.is_file()
    )


@st.cache_resource(
    show_spinner="Loading Georgian morphology; the first load can take about a minute…"
)
def load_analyzer(root, version):
    # Data and engine code participate in the cache key to avoid stale models.
    return MorphologyAnalyzer.from_project(root)


def _analyzer():
    try:
        return load_analyzer(ROOT, resource_version(ROOT))
    except (OSError, ValueError) as error:
        st.error(f"Could not load the local morphology resources: {error}")
        st.stop()


def checker_version(root):
    paths = [
        root / "data/annotation_trial.json",
        root / "data/lexicon/forms.jsonl.gz",
        root / "data/spelling/lexical_reviews.json",
    ]
    paths.extend((root / "src/ufleba_lens/spelling").glob("*.py"))
    return resource_version(root) + tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(paths)
    )


@st.cache_resource(show_spinner="Loading spelling candidates and context statistics…")
def load_checker(root, version):
    return SpellChecker.from_project(
        root, morphology=load_analyzer(root, resource_version(root))
    )


def _checker():
    return load_checker(ROOT, checker_version(ROOT))


def search_version(root):
    paths = [
        root / p
        for p in (
            "data/retrieval/passages.json",
            "data/retrieval/quality_config.json",
            "data/annotation_trial.json",
            "src/ufleba_lens/corpus.py",
        )
    ]
    paths.extend((root / "src/ufleba_lens/retrieval").glob("*.py"))
    paths.extend((root / "src/ufleba_lens/summarization").glob("*.py"))
    return resource_version(root) + tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(paths)
        if p.is_file()
    )


@st.cache_resource(show_spinner="Building passage search…")
def load_search(root, version, use_morphology):
    passages = load_passages(
        root / "data/retrieval/passages.json",
        corpus_path=root / "data/annotation_trial.json",
    )
    morphology = load_analyzer(root, resource_version(root)) if use_morphology else None
    return BM25Index(passages, tokenizer=SearchTokenizer(morphology))


@st.cache_resource(show_spinner="Loading the local embedding model…")
def load_embedder(root, revision):
    return E5Embedder.from_project(root)


@st.cache_resource(show_spinner="Embedding the source passages…")
def load_vectors(root, version):
    passages = load_passages(
        root / "data/retrieval/passages.json",
        corpus_path=root / "data/annotation_trial.json",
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


def _searcher(use_morphology, method="bm25"):
    version = search_version(ROOT)
    return load_checked_search(ROOT, version, use_morphology, method)


def qa_version(root):
    return search_version(root) + tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted((root / "src/ufleba_lens/qa").glob("*.py"))
    )


def _answerer():
    return Answerer(_searcher(True, "hybrid"))


def fol_version(root):
    paths = [
        root / "data/fol/examples.json",
        root / "data/annotation_trial.json",
        root / "src/ufleba_lens/text.py",
        root / "src/ufleba_lens/corpus.py",
        root / "src/ufleba_lens/ui/fol.py",
    ]
    paths.extend((root / "src/ufleba_lens/fol").glob("*.py"))
    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(paths)
        if p.is_file()
    )


def translation_version(root):
    paths = [
        root / "data/translation/checks.json",
        root / "data/annotation_trial.json",
        root / "src/ufleba_lens/text.py",
        root / "src/ufleba_lens/corpus.py",
        root / "src/ufleba_lens/fol/grammar.py",
        root / "src/ufleba_lens/ui/translation.py",
    ]
    paths.extend((root / "src/ufleba_lens/translation").glob("*.py"))
    paths.extend((root / "src/ufleba_lens/morphology/nouns").glob("*.py"))
    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(paths)
        if p.is_file()
    )


def analysis_view():
    with st.form("analysis"):
        text = st.text_area(
            "Georgian text",
            value="ჩვენ თანხას დაგიბრუნებთ. გამოგიგზავნით დადასტურებას.",
            max_chars=3000,
        )
        submitted = st.form_submit_button("Analyze")
    if submitted:
        if not text.strip():
            st.session_state.pop("morphology_tokens", None)
            st.info("Enter a Georgian word or sentence.")
            return
        st.session_state["morphology_tokens"] = _analyzer().analyze_text(text)
    tokens = st.session_state.get("morphology_tokens")
    if tokens is None:
        return
    st.caption(
        "Possible readings are listed together. Sentence context is needed to select one; inferred readings and unresolved source citations are labelled."
    )
    rows = []
    for token in tokens:
        for a in token["analyses"]:
            rows.append(
                {
                    "Word": token["form"],
                    "Lemma": a["lemma"],
                    "Part of speech": a["part_of_speech"].replace("_", " "),
                    "Features": "; ".join(
                        f"{key.replace('_', ' ')}: {value}"
                        for key, value in a["features"].items()
                    ),
                    "Segments": " + ".join(c["form"] for c in a["components"]),
                    "Stem + affixes": " | ".join(
                        dict.fromkeys(
                            " + ".join(
                                m["form"] or f"[{m['underlying']} omitted]"
                                for m in d["morphemes"]
                            )
                            for d in a.get("decompositions", [])
                        )
                    ),
                    "Breakdown status": a.get("decomposition_status", "unavailable"),
                    "Evidence": a["evidence"].replace("_", " "),
                    "Lemma mapping": (a["lemma_evidence"] or "").replace("_", " "),
                }
            )
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Breakdown status: complete = the rule explains the whole form; partial = the lexical host is opaque; unavailable = no supported internal split. Verb stems may include version/thematic material. JSON preserves underlying forms of omitted case markers."
        )
    unknown = list(dict.fromkeys(t["form"] for t in tokens if not t["analyses"]))
    if unknown:
        st.info("No lexical analysis: " + ", ".join(unknown))
    st.download_button(
        "Download analyses (JSON)",
        data=json.dumps(tokens, ensure_ascii=False, indent=2),
        file_name="morphology.json",
        mime="application/json",
    )


def generation_view():
    kind = st.selectbox(
        "Word class", ("verb", "noun", "adjective", "pronoun", "numeral", "proper_noun")
    )
    with st.form("generation"):
        lemma = st.text_input(
            "Lemma",
            value=_DEFAULT_LEMMAS[kind],
        )
        number = st.selectbox("Number", NUMBERS)
        features = {"number": number}
        if kind == "verb":
            features.update(
                screeve=st.selectbox("Screeve (მწკრივი)", SCREEVES[:-1]),
                person=st.selectbox("Subject person", (1, 2, 3)),
            )
            st.caption(
                "Optional object filters require explicitly supported agreement. Leaving them unspecified may return several forms."
            )
            op = st.selectbox("Object person", ("unspecified", 1, 2, 3))
            on = st.selectbox("Object number", ("unspecified", *NUMBERS))
            if op != "unspecified":
                features["object_person"] = op
            if on != "unspecified":
                features["object_number"] = on
        else:
            features["case"] = st.selectbox("Case (ბრუნვა)", CASES)
        submitted = st.form_submit_button("Generate")
    if submitted:
        try:
            forms = _analyzer().generate(lemma.strip(), kind, **features)
        except (TypeError, ValueError) as error:
            st.info(str(error))
            return
        if forms:
            st.write(" · ".join(forms))
        else:
            st.info("No supported form for this lemma and feature combination.")


def main():
    st.set_page_config(page_title="Ufleba Lens", layout="wide")
    st.title("Ufleba Lens")
    st.caption("ქართული მორფოლოგია · Georgian morphology")
    analysis, generation, spelling, meaning, search, qa, fol, translation = st.tabs(
        [
            "Analyze text",
            "Generate word forms",
            "Check spelling & grammar",
            "Sentence meaning",
            "Search passages",
            "Questions & verification",
            "Logic formulas",
            "Text translation",
        ]
    )
    with analysis:
        analysis_view()
    with generation:
        generation_view()
    with spelling:
        spelling_view(_checker)
    with meaning:
        semantics_view(ROOT, _analyzer)
    with search:
        search_view(_searcher, search_version(ROOT))
    with qa:
        qa_view(_answerer, qa_version(ROOT))
    with fol:
        fol_view(ROOT, fol_version(ROOT))
    with translation:
        translation_view(ROOT, translation_version(ROOT))
