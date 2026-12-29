import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.ui import resources as demo


@pytest.fixture
def app(monkeypatch):
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    monkeypatch.setattr(demo, "get_answerer", lambda: Answerer(BM25Index(passages)))
    return AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()


def submit(app, text, *, verify=False):
    next(w for w in app.radio if w.label == "QA mode").set_value(
        "Verify a statement" if verify else "Ask a question"
    ).run()
    next(
        w for w in app.text_area if w.label == ("Statement" if verify else "Question")
    ).set_value(text)
    next(
        w
        for w in app.button
        if w.label == ("Check statement" if verify else "Answer question")
    ).click().run()


def test_question_tab_is_lazy_and_compound_answer_keeps_both_sources(app):
    assert not app.exception and not app.get("download_button")
    assert "Questions & verification" in [t.label for t in app.tabs]
    submit(
        app, "მჭირდება თანხმობა პირდაპირი მარკეტინგისთვის და მისი გამოხმობა ფასიანია?"
    )
    assert not app.exception
    result = app.session_state["qa_result"]
    assert result["status"] == "answered"
    assert set(result["evidence_passage_ids"]) == {"P016", "P019"}
    assert any("matsne.gov.ge" in m.value for m in app.markdown)
    assert any("direct-marketing" in m.value for m in app.markdown)
    assert len(app.get("download_button")) == 1
    app.run()
    assert app.session_state["qa_result"] == result


def test_missing_quote_and_unsupported_request_do_not_leave_an_old_answer(app):
    submit(app, "კომერციული გარანტია ანაცვლებს კანონისმიერ გარანტიას?")
    submit(app, "როდიდან ითვლება დისტანციური შეძენის თანხის დაბრუნების ვადა?")
    assert app.session_state["qa_result"]["status"] == "insufficient_evidence"
    assert any("do not establish" in m.value for m in app.info)
    assert not any("კომერციული გარანტია კანონისმიერს" in m.value for m in app.markdown)
    submit(app, "გალაქტიკა?")
    assert app.session_state["qa_result"]["status"] == "unsupported"


def test_statement_mode_shows_contradiction_and_unknown_without_crashing(app):
    submit(
        app,
        "პირდაპირი მარკეტინგისთვის თანხმობა აუცილებელია და მარკეტინგის თანხმობის გამოხმობა ფასიანია.",
        verify=True,
    )
    assert app.session_state["qa_result"]["truth"] == "contradicted"
    assert any("Contradicted" in w.value for w in app.warning)
    submit(
        app,
        "პირდაპირი მარკეტინგისთვის თანხმობა აუცილებელია და პენსია 500 ლარია.",
        verify=True,
    )
    assert app.session_state["qa_result"]["truth"] == "unknown"
    assert any("Unknown:" in w.value for w in app.info)
    assert not app.exception


def test_partial_answer_does_not_hide_the_unresolved_question(app):
    submit(
        app,
        "კომერციული გარანტია ანაცვლებს კანონისმიერ გარანტიას და რამდენია მაღაზიის ტელეფონის ნომერი?",
    )
    assert app.session_state["qa_result"]["status"] == "partial"
    assert any("Partial answer" in w.value for w in app.warning)
    assert any(
        "ტელეფონის" in m.value and "Unresolved:" in m.value for m in app.markdown
    )


def test_development_paraphrase_displays_a_source_linked_answer(app):
    from tests.qa.test_paraphrases import DEVELOPMENT

    submit(app, DEVELOPMENT["questions"][0]["text"])
    assert not app.exception
    result = app.session_state["qa_result"]
    assert result["status"] == "answered"
    assert result["parts"][0]["value"] == 14
    assert result["evidence_passage_ids"] == ["P006"]
    source = result["parts"][0]["evidence"][0]["passage"]["source"]["url"]
    assert any(source in m.value for m in app.markdown)


def test_new_word_family_file_invalidates_the_qa_cache(tmp_path):
    path = tmp_path / "src/ufleba_lens/qa/phrasing.py"
    path.parent.mkdir(parents=True)
    path.write_text("# initial vocabulary")
    before = demo.qa_version(tmp_path)
    path.write_text("# changed vocabulary")
    assert demo.qa_version(tmp_path) != before


def test_explanatory_answer_is_labelled_as_a_quotation_and_keeps_provenance(app):
    submit(app, "რა არის კომერციული გარანტია?")
    result = app.session_state["qa_result"]
    assert result["status"] == "answered"
    assert result["answer_kind"] == "extractive"
    assert any("Source-based response" in w.value for w in app.success)
    assert any("Quoted source response" in w.value for w in app.caption)
    assert any(w.label == "Question interpretation" for w in app.expander)
    url = result["parts"][0]["evidence"][0]["passage"]["source"]["url"]
    assert any(url in w.value for w in app.markdown)
    assert not app.exception


def test_research_quotation_displays_its_scope_with_the_answer(app):
    submit(app, "რატომ უჯდებათ ონლაინ გამყიდველებს საქონლის ტრანსპორტირება უფრო ძვირი?")
    assert app.session_state["qa_result"]["evidence_passage_ids"] == ["P038"]
    assert any("Research scope" in w.value for w in app.caption)
    assert not app.exception


def test_vocabulary_edits_invalidate_the_cached_answerer(tmp_path):
    path = tmp_path / "data/qa/vocabulary.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"concepts": {}}')
    before = demo.qa_version(tmp_path)
    path.write_text('{"concepts": {"guarantee": ["გარანტ"]}}')
    assert demo.qa_version(tmp_path) != before


def test_answerer_resources_are_reused_until_the_qa_version_changes(monkeypatch):
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    calls = []

    def search(root, version, use_morphology, method):
        calls.append(version)
        return BM25Index(passages)

    monkeypatch.setattr(demo, "load_checked_search", search)
    demo.load_answerer.clear()
    try:
        first = demo.load_answerer(PROJECT_ROOT, "initial")
        assert demo.load_answerer(PROJECT_ROOT, "initial") is first
        assert demo.load_answerer(PROJECT_ROOT, "edited") is not first
        assert len(calls) == 2
    finally:
        demo.load_answerer.clear()


def test_blank_input_and_loading_error_clear_stale_results(app, monkeypatch):
    def broken():
        raise ValueError("Changed passage data")

    monkeypatch.setattr(demo, "get_answerer", broken)
    submit(app, " ")
    assert not app.exception and not app.error
    submit(app, "გარანტია?")
    assert any("Changed passage data" in e.value for e in app.error)
    assert not app.get("download_button")


def test_qa_cache_version_tracks_rule_edits(tmp_path):
    rule = tmp_path / "src/ufleba_lens/qa/facts.py"
    rule.parent.mkdir(parents=True)
    rule.write_text("# first")
    version = demo.qa_version(tmp_path)
    rule.write_text("# changed extraction rule")
    assert demo.qa_version(tmp_path) != version


def test_example_selector_updates_the_question_and_exposes_all_premises(app):
    next(w for w in app.selectbox if w.label == "Example question").set_value(
        "Four-premise consent inference"
    ).run()
    next(w for w in app.button if w.label == "Answer question").click().run()
    assert not app.exception
    result = app.session_state["qa_result"]
    assert result["status"] == "answered"
    assert len(result["composition"]["steps"]) == 4
    assert result["composition"]["kind"] == "scoped_inference"
    assert set(result["evidence_passage_ids"]) == {"P016", "P017", "P018", "P019"}
