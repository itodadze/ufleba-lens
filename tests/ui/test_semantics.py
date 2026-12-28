import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from tests.factories import meaning_morphology, modal_morphology
from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.references import load_references
from ufleba_lens.ui import resources as demo
from ufleba_lens.ui.semantics import dependency_dot, meaning_dot


@pytest.mark.parametrize("identifier", ["I03", "L06", "L25", "L04", "L32"])
def test_meaning_tab_renders_each_graph_and_preserves_results(identifier):
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    next(w for w in app.radio if w.label == "Meaning input").set_value(
        "Reviewed annotations"
    ).run()
    selector = next(w for w in app.selectbox if w.label == "Meaning example")
    selector.set_value(identifier).run()
    next(w for w in app.button if w.label == "Analyze sentence meaning").click().run()
    assert not app.exception
    result = app.session_state["meaning_result"]
    assert result["status"] == "supported"
    assert result["nodes"] and result["edges"] and not result["unattached_tokens"]
    assert len(app.get("graphviz_chart")) == 2
    assert len(app.get("download_button")) == 1
    reference = next(
        r for r in load_references(PROJECT_ROOT) if r.sentence["id"] == identifier
    )
    assert any(reference.explanation[0] in item.value for item in app.markdown)
    app.run()
    assert app.session_state["meaning_result"] == result


def test_georgian_labels_are_not_dot_unicode_escapes():
    result = analyze(load_references(PROJECT_ROOT)[0].sentence).to_dict()
    assert "პირობა" in dependency_dot(result)
    assert "პირობა" in meaning_dot(result)
    assert "\\u10" not in dependency_dot(result)


def test_bad_references_do_not_break_other_tabs(monkeypatch):
    def broken(root):
        raise ValueError("Reference sentence changed")

    monkeypatch.setattr("ufleba_lens.ui.semantics.load_references", broken)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    assert not app.exception
    assert "Reference sentence changed" in app.error[0].value
    assert app.text_area[0].label == "Georgian text"


def test_automatic_mode_selects_fst_readings_and_invalidates_stale_results(monkeypatch):
    engine = meaning_morphology()
    monkeypatch.setattr(demo, "get_analyzer", lambda: engine)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    next(w for w in app.button if w.label == "Analyze sentence meaning").click().run()
    assert not app.exception
    result = app.session_state["meaning_result"]
    assert result["input_mode"] == "automatic_fst" and result["status"] == "supported"
    assert result["morphology"] and len(app.get("graphviz_chart")) == 2
    text = next(w for w in app.text_area if w.label == "Sentence to understand")
    text.set_value(text.value.replace("ზღუდავს", "არღვევს")).run()
    assert not app.get("graphviz_chart")
    next(w for w in app.button if w.label == "Analyze sentence meaning").click().run()
    assert not app.exception
    assert any(
        n["label"] == "violate" for n in app.session_state["meaning_result"]["nodes"]
    )
    assert not any(
        "Reviewed interpretation of this example" in item.value for item in app.caption
    )
    next(w for w in app.radio if w.label == "Meaning input").set_value(
        "Reviewed annotations"
    ).run()
    assert not app.get("graphviz_chart")


def test_unsupported_raw_input_keeps_diagnostics_and_download(monkeypatch):
    monkeypatch.setattr(demo, "get_analyzer", meaning_morphology)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    next(w for w in app.text_area if w.label == "Sentence to understand").set_value(
        "უცნობპირობა."
    )
    next(w for w in app.button if w.label == "Analyze sentence meaning").click().run()
    assert not app.exception and not app.get("graphviz_chart")
    assert app.session_state["meaning_result"]["status"] == "unsupported"
    assert any("No usable FST reading" in item.value for item in app.info)
    assert len(app.get("download_button")) == 1


@pytest.mark.parametrize(
    "text,rule",
    [
        ("მომხმარებელს უფლება აქვს თანხა მოითხოვოს.", "simple_permission"),
        ("მოვაჭრე ვალდებულია მომხმარებელს საქონელი მიაწოდოს.", "simple_obligation"),
    ],
)
def test_new_modal_patterns_can_be_entered_in_the_demo(monkeypatch, text, rule):
    engine = modal_morphology()
    monkeypatch.setattr(demo, "get_analyzer", lambda: engine)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    next(w for w in app.text_area if w.label == "Sentence to understand").set_value(
        text
    )
    next(w for w in app.button if w.label == "Analyze sentence meaning").click().run()
    assert not app.exception
    assert app.session_state["meaning_result"]["rule"] == rule
    assert len(app.get("graphviz_chart")) == 2
