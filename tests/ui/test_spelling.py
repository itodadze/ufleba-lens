"""Checker tab preserves originals, applies only selections and passes links."""

from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from ufleba_lens.spelling.models import (
    CheckResult,
    Diagnostic,
    EditDependency,
    Issue,
    Suggestion,
)
from ufleba_lens.ui import resources as demo


def test_nested_grammar_rule_edits_invalidate_the_checker_cache(tmp_path):
    rule = tmp_path / "src/ufleba_lens/spelling/grammar_rules/subject_agreement.py"
    rule.parent.mkdir(parents=True)
    rule.write_text("# first rule version\n")
    before = demo.checker_version(tmp_path)
    rule.write_text("# revised rule version\n")
    assert demo.checker_version(tmp_path) != before


def test_lexical_property_edits_invalidate_the_checker_cache(tmp_path):
    lexicon = tmp_path / "data/lexicon/grammar.json"
    lexicon.parent.mkdir(parents=True)
    lexicon.write_text("{}")
    before = demo.checker_version(tmp_path)
    lexicon.write_text('{"schema_version": "1.0"}')
    assert demo.checker_version(tmp_path) != before


def test_shared_lexicon_loader_edits_invalidate_the_checker_cache(tmp_path):
    loader = tmp_path / "src/ufleba_lens/lexicon/grammar.py"
    loader.parent.mkdir(parents=True)
    loader.write_text("# first")
    before = demo.checker_version(tmp_path)
    loader.write_text("# revised")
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


@pytest.fixture
def result_app(monkeypatch):
    def create(check):
        monkeypatch.setattr(
            demo, "load_checker", lambda root, version: SimpleNamespace(check=check)
        )
        return AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()

    return create


def test_no_proposal_with_abstention_is_not_displayed_as_clean(result_app):
    def check(text, **kwargs):
        return CheckResult(
            text,
            (),
            (
                Diagnostic(
                    "ambiguous_roles", "Clause roles", "Two possible roles.", 0, 4
                ),
            ),
        )

    app = result_app(check)
    widget(app, "button", "Check text").click().run()
    assert not app.exception and not app.success
    assert any("abstained" in item.value for item in app.info)
    coverage = next(d.value for d in app.dataframe if "Code" in d.value.columns)
    assert coverage["Code"].tolist() == ["ambiguous_roles"]


def test_preview_warns_when_a_required_edit_is_not_selected(result_app):
    def check(text, **kwargs):
        return CheckResult(
            text,
            (
                Issue(
                    "modifier.nominative",
                    "grammar",
                    0,
                    6,
                    "კარგმა",
                    "Nominative modifier.",
                    (Suggestion("კარგი", 0, 2, 0),),
                    dependencies=(
                        EditDependency(
                            7, 12, "ნივთს", ("ნივთი",), "Needs the noun correction."
                        ),
                    ),
                ),
                Issue(
                    "class1.object.aorist_optative",
                    "grammar",
                    7,
                    12,
                    "ნივთს",
                    "Nominative object.",
                    (Suggestion("ნივთი", 0, 1, 0),),
                ),
            ),
        )

    app = result_app(check)
    widget(app, "text_area", "Text to check").set_value("კარგმა ნივთს")
    widget(app, "button", "Check text").click().run()
    widget(app, "selectbox", "Correction for კარგმა").set_value("კარგი").run()
    widget(app, "button", "Preview selected corrections").click().run()
    assert any("ნივთს" in item.value for item in app.warning)
    assert not any(item.value == "კარგი ნივთს" for item in app.code)
    widget(app, "selectbox", "Correction for ნივთს").set_value("ნივთი").run()
    widget(app, "button", "Preview selected corrections").click().run()
    assert not app.exception and not app.warning
    assert any(item.value == "კარგი ნივთი" for item in app.code)


def test_changed_text_hides_old_corrections_until_rechecked(app):
    app, _ = app
    widget(app, "button", "Check text").click().run()
    assert widget(app, "selectbox", "Correction for მივიღე")
    widget(app, "text_area", "Text to check").set_value("ჩვენ მივიღეთ ნივთი.").run()
    assert any("Check text again" in item.value for item in app.info)
    assert not any(item.label.startswith("Correction for ") for item in app.selectbox)


def test_changed_report_resets_previously_selected_corrections(result_app):
    count = 0

    def check(text, **kwargs):
        nonlocal count
        count += 1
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
                    f"Evidence revision {count}.",
                    (Suggestion("მივიღეთ", 0, 1, 0),),
                ),
            ),
        )

    app = result_app(check)
    widget(app, "button", "Check text").click().run()
    widget(app, "selectbox", "Correction for მივიღე").set_value("მივიღეთ").run()
    widget(app, "button", "Check text").click().run()
    assert widget(app, "selectbox", "Correction for მივიღე").value == "Keep original"
