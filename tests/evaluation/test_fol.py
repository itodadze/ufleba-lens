from tests import PROJECT_ROOT
from ufleba_lens.evaluation.fol import evaluate


def test_fol_report_separates_exercises_from_quotes_and_reports_reference_matches():
    report = evaluate(PROJECT_ROOT)
    assert report["metrics"] == {
        "examples": 5,
        "formula_and_construction_matches": 5,
        "corpus_quotations": 2,
        "authored_exercises": 3,
    }
    assert "not held-out" in report["note"]
    assert "src/ufleba_lens/fol/grammar.py" in report["inputs"]
    assert "data/annotation_trial.json" in report["inputs"]
