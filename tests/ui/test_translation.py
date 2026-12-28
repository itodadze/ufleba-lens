import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from ufleba_lens.ui import resources as demo


def app():
    return AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()


def submit(view, text=None):
    if text is not None:
        next(w for w in view.text_area if w.label == "Text to translate").set_value(
            text
        )
    next(w for w in view.button if w.label == "Translate text").click().run()


def test_default_translation_keeps_deadline_roles_and_persists():
    view = app()
    assert not view.exception and not view.get("download_button")
    submit(view)
    result = view.session_state["text_translation_result"]
    assert result["status"] == "supported" and result["target_language"] == "en"
    assert "within 14 days" in result["translation"]
    assert result["meaning"]["modality"] == "required"
    assert any(result["translation"] == m.value for m in view.markdown)
    assert len(view.get("download_button")) == 1
    view.run()
    assert view.session_state["text_translation_result"] == result


def test_direction_changes_clear_stale_output_and_support_reverse_translation():
    view = app()
    submit(view)
    next(w for w in view.radio if w.label == "Translation direction").set_value(
        "English → Georgian"
    ).run()
    assert not view.get("download_button")
    submit(view, "The buyer has the right to request a refund.")
    result = view.session_state["text_translation_result"]
    assert not view.exception and result["source_language"] == "en"
    assert result["translation"] == "მყიდველს უფლება აქვს თანხის დაბრუნება მოითხოვოს."


def test_unresolved_input_does_not_leave_the_previous_translation():
    view = app()
    submit(view)
    submit(view, "ყველა მოვაჭრე არ არის ვალდებული მომხმარებელს თანხა დაუბრუნოს.")
    assert view.session_state["text_translation_result"]["status"] == "ambiguous"
    assert view.session_state["text_translation_result"]["translation"] is None
    assert any("unresolved ambiguity" in i.value for i in view.info)
    assert not any(m.value == "Translated text" for m in view.subheader)
    submit(view, " ")
    assert view.session_state["text_translation_result"]["status"] == "unsupported"
    assert not view.exception


def test_complex_deadline_example_keeps_exception_in_deadline_fields():
    view = app()
    next(w for w in view.selectbox if w.label == "Text translation example").set_value(
        "D07"
    ).run()
    submit(view)
    result = view.session_state["text_translation_result"]
    assert result["meaning"]["modality"] == "required"
    assert result["meaning"]["deadline"]["contract_condition"] is False
    assert result["meaning"]["manner"] == "without_delay"
    assert (
        "; unless the contract provides otherwise, the deadline"
        in result["translation"]
    )


def test_text_translation_does_not_load_embedding_or_full_morphology_models(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Text transfer uses only its small noun FST")

    monkeypatch.setattr(demo, "get_analyzer", forbidden)
    monkeypatch.setattr(demo, "load_embedder", forbidden)
    view = app()
    submit(view)
    assert (
        not view.exception
        and view.session_state["text_translation_result"]["status"] == "supported"
    )


def test_bad_translation_examples_leave_other_tabs_available(monkeypatch):
    def broken(root):
        raise ValueError("Quoted translation reference changed")

    monkeypatch.setattr("ufleba_lens.ui.translation.load_checks", broken)
    view = app()
    assert not view.exception
    assert any("Quoted translation reference changed" in e.value for e in view.error)
    assert view.text_area[0].label == "Georgian text"


@pytest.mark.parametrize(
    "module", ["transfer/georgian.py", "backends/tbilisi.py", "validation.py"]
)
def test_translation_version_tracks_nested_rules_and_model_changes(tmp_path, module):
    rule = tmp_path / "src/ufleba_lens/translation" / module
    rule.parent.mkdir(parents=True)
    rule.write_text("# first")
    version = demo.translation_version(tmp_path)
    rule.write_text("# changed rule")
    assert demo.translation_version(tmp_path) != version


def test_broad_example_uses_local_model_and_marks_unavailable_meaning_checks(
    monkeypatch,
):
    from types import SimpleNamespace

    model = SimpleNamespace(
        translate=lambda *a: "The item ordered online arrived damaged.",
        metadata={"revision": "test"},
    )
    monkeypatch.setattr("ufleba_lens.ui.resources.get_translator", lambda *a: model)
    view = app()
    next(w for w in view.selectbox if w.label == "Text translation example").set_value(
        "Damaged delivery"
    ).run()
    submit(view)
    result = view.session_state["text_translation_result"]
    assert not view.exception and result["method"] == "pretrained"
    assert result["target_meaning_checked"] is False and view.warning


def test_missing_local_model_clears_old_result_and_shows_actionable_error(monkeypatch):
    from ufleba_lens.translation.backends.nllb import ModelUnavailable

    def missing(*args):
        raise ModelUnavailable("Prepare the local model")

    monkeypatch.setattr("ufleba_lens.ui.resources.get_translator", missing)
    view = app()
    submit(view)
    submit(view, "ამანათი დაიკარგა.")
    assert not view.exception
    assert any("Prepare the local model" in e.value for e in view.error)
    assert not view.get("download_button")
    assert "text_translation_result" not in view.session_state


def test_changing_method_hides_the_previous_result():
    view = app()
    submit(view)
    next(w for w in view.radio if w.label == "Translation method").set_value(
        "Controlled rules only"
    ).run()
    assert not view.get("download_button")
