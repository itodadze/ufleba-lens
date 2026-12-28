"""Search form, source rendering, failures, persistence and resource caching."""

import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from tests.factories import meaning_morphology
from tests.retrieval.factories import MatrixEncoder
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.evidence import EvidenceIndex, EvidencePolicy
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.retrieval.vector import VectorIndex
from ufleba_lens.ui import resources as demo


@pytest.fixture
def app(monkeypatch):
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    indexes = {
        False: BM25Index(passages),
        True: BM25Index(passages, tokenizer=SearchTokenizer(meaning_morphology())),
    }
    vector = VectorIndex(
        passages,
        MatrixEncoder([[1, 0] if p.id == "P001" else [0, 1] for p in passages], [1, 0]),
    )

    def load(use_morphology, method):
        if method == "vector":
            return vector
        if method == "hybrid":
            return HybridIndex(indexes[use_morphology], vector)
        return indexes[use_morphology]

    monkeypatch.setattr(demo, "get_search", load)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    next(w for w in app.radio if w.label == "Search method").set_value("BM25")
    return app


def submit(app, query):
    next(w for w in app.text_input if w.label == "Search Georgian passages").set_value(
        query
    )
    next(w for w in app.button if w.label == "Search passages").click().run()


def test_search_tab_is_lazy_and_results_keep_citations_and_context(app):
    assert not app.exception
    assert not app.get("download_button")
    assert "Search passages" in [t.label for t in app.tabs]
    submit(app, "კომერციული გარანტია")
    assert not app.exception
    result = app.session_state["passage_search_result"]
    assert result["normalization"] == "fst_unambiguous_lemmas"
    assert result["hits"][0]["passage"]["id"] == "P001"
    assert any("gcca.gov.ge" in m.value for m in app.markdown)
    assert any("Agency explanation" in m.value for m in app.markdown)
    assert len(app.get("download_button")) == 1
    assert result["summary"]["status"] == "summarized"
    assert any(h.value == "Extractive summary" for h in app.subheader)
    evidence = {h["passage"]["id"]: h["passage"] for h in result["hits"]}
    for sentence in result["summary"]["sentences"]:
        quote = evidence[sentence["passage_id"]]["text"]
        assert quote[sentence["start"] : sentence["end"]] == sentence["text"]
    app.run()
    assert app.session_state["passage_search_result"] == result


def test_exact_word_mode_and_new_query_replace_previous_results(app):
    submit(app, "კომერციული გარანტია")
    next(w for w in app.radio if w.label == "Word matching").set_value(
        "Exact word forms"
    )
    submit(app, "საქონლის მიწოდების ვადა")
    assert not app.exception
    result = app.session_state["passage_search_result"]
    assert result["normalization"] == "surface_forms"
    assert result["hits"][0]["passage"]["id"] == "P008"
    assert result["query"] == "საქონლის მიწოდების ვადა"


def test_unmatched_and_blank_queries_do_not_leave_old_results(app):
    submit(app, "კომერციული გარანტია")
    submit(app, "გალაქტიკა ასტრომეტრია")
    assert not app.session_state["passage_search_result"]["hits"]
    assert (
        app.session_state["passage_search_result"]["summary"]["status"]
        == "insufficient_evidence"
    )
    assert not any(h.value == "Extractive summary" for h in app.subheader)
    assert any("No sufficiently relevant evidence" in item.value for item in app.info)
    submit(app, "  ")
    assert not app.exception
    assert not app.get("download_button")
    assert any("Enter useful search words" in item.value for item in app.info)


def test_blank_query_does_not_compile_the_fst(app, monkeypatch):
    monkeypatch.setattr(
        demo,
        "get_search",
        lambda enabled, method: pytest.fail("Blank query should not load an index"),
    )
    submit(app, "?! და ან")
    assert not app.exception


def test_bad_search_data_is_explained_without_breaking_other_tabs(app, monkeypatch):
    def broken(enabled, method):
        raise ValueError("Passage quote changed")

    monkeypatch.setattr(demo, "get_search", broken)
    submit(app, "გარანტია")
    assert not app.exception
    assert any("Passage quote changed" in e.value for e in app.error)
    assert app.text_area[0].label == "Georgian text"


def test_search_cache_version_tracks_passage_and_tokenizer_edits(tmp_path):
    data = tmp_path / "data/retrieval/passages.json"
    data.parent.mkdir(parents=True)
    data.write_text("first")
    version = demo.search_version(tmp_path)
    data.write_text("second version")
    assert demo.search_version(tmp_path) != version
    engine = tmp_path / "src/ufleba_lens/retrieval/tokenizer.py"
    engine.parent.mkdir(parents=True)
    engine.write_text("# first")
    version = demo.search_version(tmp_path)
    engine.write_text("# second version")
    assert demo.search_version(tmp_path) != version
    summarizer = tmp_path / "src/ufleba_lens/summarization/extractive.py"
    summarizer.parent.mkdir(parents=True)
    summarizer.write_text("# first")
    version = demo.search_version(tmp_path)
    summarizer.write_text("# changed summary algorithm")
    assert demo.search_version(tmp_path) != version


def test_surface_index_does_not_load_morphology(monkeypatch):
    demo.load_search.clear()
    monkeypatch.setattr(
        demo,
        "load_analyzer",
        lambda *args: pytest.fail("Surface mode must not load morphology"),
    )
    index = demo.load_search(PROJECT_ROOT, demo.search_version(PROJECT_ROOT), False)
    assert index.search("კომერციული გარანტია")[0].passage.id == "P001"
    demo.load_search.clear()


@pytest.mark.parametrize(
    "label,method", [("Hybrid", "hybrid"), ("Vector similarity", "vector")]
)
def test_vector_and_hybrid_modes_show_distinct_scores_and_keep_sources(
    app, label, method
):
    next(w for w in app.radio if w.label == "Search method").set_value(label)
    submit(app, "კომერციული გარანტია")
    assert not app.exception
    result = app.session_state["passage_search_result"]
    assert result["method"] == method
    hit = result["hits"][0]
    assert hit["passage"]["id"] == "P001" and hit["vector_score"] is not None
    assert any("gcca.gov.ge" in m.value for m in app.markdown)
    if method == "hybrid":
        assert hit["bm25_score"] is not None and hit["bm25_rank"] == 1
        assert result["fusion"] == "reciprocal_rank"
    else:
        assert hit["bm25_score"] is None


def test_rejected_vector_neighbors_are_explained_and_not_shown_as_evidence(
    app, monkeypatch
):
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    bm25 = BM25Index(passages)
    vector = VectorIndex(passages, MatrixEncoder([[1, 0] for _ in passages], [1, 0]))
    checked = EvidenceIndex(vector, bm25, vector, EvidencePolicy(1, 1, 2))
    monkeypatch.setattr(demo, "get_search", lambda enabled, method: checked)
    next(w for w in app.radio if w.label == "Search method").set_value(
        "Vector similarity"
    )
    submit(app, "გალაქტიკა ასტრონომია")
    assert not app.exception
    result = app.session_state["passage_search_result"]
    assert not result["hits"] and result["relevance_check"]["status"] == "insufficient"
    assert result["summary"]["status"] == "insufficient_evidence"
    assert not result["summary"]["sentences"]
    assert any("No sufficiently relevant evidence" in item.value for item in app.info)
    assert not any("gcca.gov.ge" in item.value for item in app.markdown)
    assert result["relevance_check"]["checks"]


def test_summary_target_is_applied_and_new_search_replaces_the_summary(app):
    next(s for s in app.slider if s.label == "Summary target (sentences)").set_value(1)
    submit(app, "კომერციული გარანტია არ ანაცვლებს კანონისმიერ გარანტიას")
    result = app.session_state["passage_search_result"]
    assert result["summary"]["target_sentences"] == 1
    assert len(result["summary"]["sentences"]) == 3
    assert {s["passage_id"] for s in result["summary"]["sentences"]} == {"P001"}
    submit(app, "საქონლის მიწოდების ვადა")
    result = app.session_state["passage_search_result"]
    assert result["summary"]["sentences"][0]["passage_id"] == "P008"
    assert not app.exception


def test_omitted_complement_is_explained_in_the_summary_ui(app, monkeypatch):
    from dataclasses import replace

    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    sources = [
        replace(passages[0], id=f"T{i}", title="", text=text)
        for i, text in enumerate(
            ("თანხმობა ფორმა წერილობითია.", "გამოხმობა ნებადართულია.")
        )
    ]
    monkeypatch.setattr(demo, "get_search", lambda enabled, method: BM25Index(sources))
    next(s for s in app.slider if s.label == "Summary target (sentences)").set_value(1)
    submit(app, "თანხმობა ფორმა გამოხმობა")
    assert not app.exception
    summary = app.session_state["passage_search_result"]["summary"]
    assert summary["omitted_passage_ids"] == ("T1",)
    assert any("Increase the target" in item.value for item in app.info)


def test_source_group_overrun_is_visible_in_the_summary_ui(app):
    next(s for s in app.slider if s.label == "Summary target (sentences)").set_value(1)
    submit(app, "კომერციული გარანტია არ ანაცვლებს კანონისმიერ გარანტიას")
    assert app.session_state["passage_search_result"]["summary"]["budget_exceeded"]
    assert any("first source passage was kept whole" in item.value for item in app.info)


def test_weak_complement_warns_even_when_the_summary_has_spare_space(app, monkeypatch):
    from dataclasses import replace

    original = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )[0]
    sources = [
        replace(original, id=f"T{i}", title="", text=text)
        for i, text in enumerate(
            ("თანხმობა ფორმა წერილობითია.", "გამოხმობა ნებადართულია.")
        )
    ]
    monkeypatch.setattr(demo, "get_search", lambda enabled, method: BM25Index(sources))
    next(s for s in app.slider if s.label == "Summary target (sentences)").set_value(5)
    submit(app, "თანხმობა ფორმა წერილობითია გამოხმობა")
    result = app.session_state["passage_search_result"]["summary"]
    assert result["coverage_status"] == "uncertain_relevance"
    assert not result["omitted_passage_ids"] and result["review_passage_ids"]
    assert any("despite spare space" in item.value for item in app.info)
    assert any("T1" in item.value for item in app.caption)


def test_selection_helper_edits_invalidate_the_search_cache(tmp_path):
    helper = tmp_path / "src/ufleba_lens/summarization/selection.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("# first selection version")
    before = demo.search_version(tmp_path)
    helper.write_text("# changed selection version")
    assert demo.search_version(tmp_path) != before
