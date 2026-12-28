"""Exercise Streamlit forms, unknown input and downloads without full compilation."""

from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from tests import PROJECT_ROOT
from ufleba_lens.ui import resources as demo


@pytest.fixture
def app(monkeypatch):
    analysis = {
        "lemma": "მიღება",
        "part_of_speech": "verb",
        "features": {"person": 1},
        "evidence": "reviewed",
        "lemma_evidence": "reviewed",
        "components": [],
        "decomposition_status": "complete",
        "decompositions": [
            {"morphemes": [{"form": part} for part in ("მი", "ვ", "იღ", "ე")]}
        ],
    }
    analyzer = SimpleNamespace(
        analyze_text=lambda text: [
            {
                "form": text,
                "start": 0,
                "end": len(text),
                "analyses": [] if text == "უცნობი" else [analysis],
            }
        ],
        generate=lambda lemma, pos, **features: (
            ("მივიღე",) if lemma == "მიღება" else ()
        ),
    )
    demo.load_analyzer.clear()
    monkeypatch.setattr(demo.MorphologyAnalyzer, "from_project", lambda root: analyzer)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    app.run()
    yield app
    demo.load_analyzer.clear()


def test_analysis_results_and_download_persist_on_rerun(app):
    app.text_area[0].set_value("მივიღე")
    app.button[0].click().run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["Lemma"] == "მიღება"
    assert app.dataframe[0].value.iloc[0]["Stem + affixes"] == "მი + ვ + იღ + ე"
    assert app.dataframe[0].value.iloc[0]["Breakdown status"] == "complete"
    assert len(app.get("download_button")) == 1
    app.run()
    assert len([d for d in app.dataframe if "Lemma" in d.value.columns]) == 1


def test_unknown_and_empty_text_are_explained(app):
    app.text_area[0].set_value("უცნობი")
    app.button[0].click().run()
    assert not app.exception
    assert "უცნობი" in app.info[0].value
    app.text_area[0].set_value(" ")
    app.button[0].click().run()
    assert "Enter" in app.info[0].value


def test_generation_form_and_unsupported_lemma(app):
    app.button[1].click().run()
    assert not app.exception
    assert any("მივიღე" in item.value for item in app.markdown)
    app.text_input[0].set_value("უცნობი")
    app.button[1].click().run()
    assert "No supported form" in app.info[0].value


def test_engine_edits_invalidate_the_resource_cache(tmp_path):
    nouns = tmp_path / "data/fst/expanded/nouns.csv"
    nouns.parent.mkdir(parents=True)
    nouns.write_text("lemma,stem\n")
    engine = tmp_path / "src/ufleba_lens/morphology/models.py"
    engine.parent.mkdir(parents=True)
    engine.write_text("# first version\n")
    before = demo.morphology_version(tmp_path)
    engine.write_text("# updated engine and result schema\n")
    assert demo.morphology_version(tmp_path) != before
