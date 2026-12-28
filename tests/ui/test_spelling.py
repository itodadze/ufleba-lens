"""Checker tab preserves originals, applies only selections and passes links."""

from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from ufleba_lens.spelling.models import CheckResult, Issue, Suggestion
from ufleba_lens.ui import resources as demo


def test_nested_grammar_rule_edits_invalidate_the_checker_cache(tmp_path):
    rule = tmp_path / "src/ufleba_lens/spelling/grammar_rules/subject_agreement.py"
    rule.parent.mkdir(parents=True)
    rule.write_text("# first rule version\n")
    before = demo.checker_version(tmp_path)
    rule.write_text("# revised rule version\n")
    assert demo.checker_version(tmp_path) != before


def widget(app, kind, label):
    return next(item for item in app.get(kind) if item.label == label)


@pytest.fixture
def app(monkeypatch):
    calls = []

    def check(text, **links):
        calls.append(links)
        start = text.index("მივიღე")
        return CheckResult(
            text,
            (
                Issue(
                    "subject.first_plural",
                    "grammar",
                    start,
                    start + 6,
                    "მივიღე",
                    "Subject number mismatch.",
                    (Suggestion("მივიღეთ", 0, 1, 0),),
                ),
            ),
        )

    monkeypatch.setattr(
        demo, "load_checker", lambda root, version: SimpleNamespace(check=check)
    )
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    return app, calls


def test_checker_preview_changes_only_the_selected_span(app):
    app, _ = app
    text = "ჩვენ  მივიღე\nნივთი."
    widget(app, "text_area", "Text to check").set_value(text)
    widget(app, "button", "Check text").click().run()
    assert not app.exception
    assert app.session_state["spelling_result"]["text"] == text
    widget(app, "button", "Preview selected corrections").click().run()
    assert any(item.value == text for item in app.code)
    widget(app, "selectbox", "Correction for მივიღე").set_value("მივიღეთ").run()
    widget(app, "button", "Preview selected corrections").click().run()
    assert any(item.value == "ჩვენ  მივიღეთ\nნივთი." for item in app.code)
    assert len(app.get("download_button")) == 1


def test_known_syntax_uses_one_based_ui_indices_and_zero_based_api(app):
    app, calls = app
    widget(app, "text_area", "Text to check").set_value("ჩვენ ნივთი მივიღე.")
    widget(app, "number_input", "Predicate token (0 = none)").set_value(3)
    widget(app, "number_input", "Subject token (0 = omitted)").set_value(1)
    widget(app, "number_input", "Direct object token (0 = omitted)").set_value(2)
    widget(app, "button", "Check text").click().run()
    assert not app.exception
    (link,) = calls[0]["clause_links"]
    assert (link.predicate, link.subject, link.direct_object) == (2, 0, 1)


def test_missing_predicate_is_explained_before_checking(app):
    app, calls = app
    widget(app, "number_input", "Subject token (0 = omitted)").set_value(1)
    widget(app, "button", "Check text").click().run()
    assert not calls
    assert "predicate" in app.error[0].value
