from dataclasses import replace

from tests import PROJECT_ROOT
from tests.factories import meaning_morphology, modal_morphology
from ufleba_lens.evaluation import semantics
from ufleba_lens.evaluation.semantics import evaluate


def test_five_reference_graphs_are_scored_with_explicit_input_scope():
    report = evaluate(PROJECT_ROOT)
    assert len(report["cases"]) == 5
    assert all(case["exact"] for case in report["cases"])
    assert report["metrics"]["roles"]["tp"] == 39
    assert report["metrics"]["references"]["tp"] == 8
    assert "supplied reviewed morphology" in report["note"]


def test_raw_evaluation_uses_fsts_and_reports_missing_coverage_separately():
    report = evaluate(PROJECT_ROOT, morphology=meaning_morphology())
    assert report["input_mode"] == "automatic_fst"
    assert sum(c["exact"] for c in report["cases"]) == 1
    assert report["metrics"]["roles"]["fn"] > 0
    assert all("selection" in c for c in report["cases"])
    assert "not general parsing" in report["note"]
    assert "data/fst/lexical_reviews.json" in report["inputs"]


def test_coverage_evaluation_checks_roles_not_just_supported_status(monkeypatch):
    engine = modal_morphology()
    report = semantics.evaluate_coverage(PROJECT_ROOT, engine)
    assert report["total"] == report["matched"] == 24
    original = semantics.analyze_text

    def missing_patient(text, morphology):
        result = original(text, morphology)
        return replace(
            result,
            analysis=replace(
                result.analysis,
                edges=tuple(
                    e for e in result.analysis.edges if e.relation != "patient"
                ),
            ),
        )

    monkeypatch.setattr(semantics, "analyze_text", missing_patient)
    report = semantics.evaluate_coverage(PROJECT_ROOT, engine)
    assert report["matched"] == 12  # Only the abstention cases still pass.


def test_a_missing_role_is_reported_instead_of_counting_every_example_as_correct(
    monkeypatch,
):
    original = semantics.analyze

    def missing_role(sentence):
        result = original(sentence)
        if sentence["id"] == "I03":
            result = replace(
                result, edges=tuple(e for e in result.edges if e.relation != "patient")
            )
        return result

    monkeypatch.setattr(semantics, "analyze", missing_role)
    report = evaluate(PROJECT_ROOT)
    assert report["metrics"]["roles"]["fn"] == 2
    assert report["metrics"]["roles"]["recall"] < 1
    assert sum(case["exact"] for case in report["cases"]) == 4
