import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from ufleba_lens.ui import streamlit_app as demo


def app():
    return AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()


def submit(view, text=None):
    if text is not None:
        next(w for w in view.text_area if w.label == "Sentence to formalize").set_value(
            text
        )
    next(w for w in view.button if w.label == "Translate to logic").click().run()


@pytest.mark.parametrize("identifier", ["F01", "F02", "F03", "F04", "F05"])
def test_five_logic_examples_render_formulas_glossary_and_provenance(identifier):
    view = app()
    next(w for w in view.selectbox if w.label == "Logic example").set_value(
        identifier
    ).run()
    submit(view)
    assert not view.exception
    result = view.session_state["fol_result"]
    assert result["status"] == "supported" and result["formula"]
    assert result["unicode"] in [c.value for c in view.code]
    assert result["glossary"]
    assert len(view.get("download_button")) == 1
    quoted = identifier in {"F04", "F05"}
    assert any("Stored source" in m.value for m in view.markdown) == quoted
    view.run()
    assert view.session_state["fol_result"] == result


def test_editing_a_quote_changes_formula_without_inheriting_source_attribution():
    view = app()
    submit(view)
    assert any("Stored source" in m.value for m in view.markdown)
    submit(view, "ნივთი ნაკლიანია, თუ იგი შეთანხმებული ხარისხისაა.")
    assert view.session_state["fol_result"]["status"] == "supported"
    assert "Defective" in view.session_state["fol_result"]["ascii"]
    assert not any("Stored source" in m.value for m in view.markdown)
    assert any("authored variation" in c.value for c in view.caption)


def test_ambiguous_and_unsupported_inputs_clear_the_previous_formula():
    view = app()
    submit(view)
    submit(view, "ყველა ნივთი არ არის უნაკლო.")
    assert view.session_state["fol_result"]["status"] == "ambiguous"
    assert not any("∀" in c.value or "forall " in c.value for c in view.code)
    assert any("ambiguous" in i.value for i in view.info)
    submit(view, " ")
    assert view.session_state["fol_result"]["status"] == "unsupported"
    assert not any("∀" in c.value or "forall " in c.value for c in view.code)
    assert not view.exception


def test_logic_translation_does_not_compile_morphology_or_load_embeddings(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The controlled FOL grammar needs no statistical or FST model load")

    monkeypatch.setattr(demo, "_analyzer", forbidden)
    monkeypatch.setattr(demo, "load_embedder", forbidden)
    view = app()
    submit(view)
    assert (
        not view.exception and view.session_state["fol_result"]["status"] == "supported"
    )


def test_bad_examples_do_not_break_other_app_tabs(monkeypatch):
    def broken(root):
        raise ValueError("Quoted logic example changed")

    monkeypatch.setattr("ufleba_lens.ui.fol.load_examples", broken)
    view = app()
    assert not view.exception
    assert any("Quoted logic example changed" in e.value for e in view.error)
    assert view.text_area[0].label == "Georgian text"


def test_logic_version_tracks_grammar_and_example_changes(tmp_path):
    path = tmp_path / "src/ufleba_lens/fol/grammar.py"
    path.parent.mkdir(parents=True)
    path.write_text("# first")
    version = demo.fol_version(tmp_path)
    path.write_text("# updated grammar")
    assert demo.fol_version(tmp_path) != version
