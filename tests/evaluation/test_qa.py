import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.qa import build_answerer, evaluate, load_checks


def test_report_scores_values_and_sources_and_labels_development_scope():
    report = evaluate(PROJECT_ROOT, build_answerer(PROJECT_ROOT))
    metrics = report["metrics"]
    assert metrics["question_cases"] == metrics["strict_question_matches"] == 31
    assert metrics["multi_passage_questions"] == metrics["multi_passage_matches"] == 11
    assert metrics["statement_cases"] == metrics["strict_statement_matches"] == 15
    assert metrics["exact_cited_quotes"] == metrics["cited_quotes"] > 0
    assert metrics["derived_conclusions"] == 3
    assert metrics["evidence_compositions"] == 7
    assert "not held-out" in report["note"]
    assert "src/ufleba_lens/qa/engine.py" in report["inputs"]


def test_numeric_zero_does_not_match_a_boolean_fact(monkeypatch):
    answerer = build_answerer(PROJECT_ROOT)
    original = answerer.answer

    def numeric_boolean(text):
        result = original(text)
        for part in result["parts"]:
            if (
                part["relation"] == "guarantee_replaces"
                and part["status"] == "resolved"
            ):
                part["value"] = 0
        return result

    monkeypatch.setattr(answerer, "answer", numeric_boolean)
    report = evaluate(PROJECT_ROOT, answerer)
    assert not report["questions"][0]["matched"]
    assert report["metrics"]["fact_slots"]["fp"] > 0
    assert report["metrics"]["fact_slots"]["fn"] > 0


@pytest.mark.parametrize(
    "change", ["unknown_source", "duplicate_id", "bad_truth", "bad_relation"]
)
def test_bad_evaluation_labels_are_rejected(tmp_path, change):
    book = json.loads((PROJECT_ROOT / "data/qa/checks.json").read_text())
    if change == "unknown_source":
        book["questions"][0]["passage_ids"] = ["MISSING"]
    elif change == "duplicate_id":
        book["questions"][1]["id"] = book["questions"][0]["id"]
    elif change == "bad_truth":
        book["statements"][0]["truth"] = "probably"
    else:
        book["questions"][0]["facts"] = {"not_a_relation": True}
    path = tmp_path / "checks.json"
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError):
        load_checks(path, {f"P{i:03}" for i in range(1, 21)})
