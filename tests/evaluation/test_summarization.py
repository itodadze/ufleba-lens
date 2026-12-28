import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.summarization import evaluate_cases, load_checks
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.retrieval.passages import load_passages


def test_invalid_evidence_and_reference_metadata_are_rejected(tmp_path):
    book = json.loads((PROJECT_ROOT / "data/summarization/checks.json").read_text())
    ids = {f"P{i:03}" for i in range(1, 43)}
    book["cases"][0]["relevant_passage_ids"] = ["P020"]
    path = tmp_path / "checks.json"
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError, match="candidate pack"):
        load_checks(path, ids)
    book["cases"][0]["reference"] = "..."
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError, match="reference"):
        load_checks(path, ids)


def test_missing_output_remains_in_summary_denominators():
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / CORPUS_PATH,
    )
    case = {
        "id": "toy",
        "split": "evaluation",
        "query": "x",
        "passage_ids": ["P001"],
        "relevant_passage_ids": ["P001"],
        "reference": "ქართული ტექსტი",
        "target_sentences": 1,
    }
    report = evaluate_cases([case], passages, tokenizer=lambda _: ())
    scores = report["sets"]["evaluation"]
    assert scores["cases"] == 1 and scores["nonempty_outputs"] == 0
    assert scores["mean_scores"]["textrank"]["rouge1"]["f1"] == 0
    assert scores["source_coverage"]["fn"] == 1


def test_quotes_and_soft_budget_overruns_are_reported_separately():
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / CORPUS_PATH,
    )
    case = {
        "id": "toy",
        "split": "evaluation",
        "query": "",
        "passage_ids": ["P001"],
        "relevant_passage_ids": ["P001"],
        "reference": passages[0].text,
        "target_sentences": 1,
    }
    report = evaluate_cases([case], passages)
    scores = report["sets"]["evaluation"]
    assert scores["mean_scores"]["textrank"]["rougeL"]["f1"] == 1
    assert scores["source_sentences"] == scores["exact_source_sentences"] == 3
    assert scores["soft_budget_overruns"] == 1
