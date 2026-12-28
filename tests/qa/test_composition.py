"""Every evidence combination needs all premises, independent of passage IDs."""

import json
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages

BOOK = json.loads((PROJECT_ROOT / "data/qa/checks.json").read_text())
CASES = [
    c
    for c in BOOK["questions"]
    if c["id"] in {"Q21", "Q22", "Q23", "Q24", "Q25", "Q26"}
]


@pytest.fixture(scope="module")
def passages():
    return load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_composition_exposes_every_premise_and_source(case, passages):
    result = Answerer(BM25Index(passages)).answer(case["text"])
    composition = result["composition"]
    assert composition and len(composition["steps"]) == len(case["facts"])
    assert {s["relation"]: s["value"] for s in composition["steps"]} == case["facts"]
    assert {pid for s in composition["steps"] for pid in s["passage_ids"]} == set(
        case["passage_ids"]
    )
    for missing in case["passage_ids"]:
        partial = Answerer(BM25Index([p for p in passages if p.id != missing])).answer(
            case["text"]
        )
        assert partial["status"] != "answered" and partial["composition"] is None


def test_composition_uses_quote_values_and_does_not_depend_on_passage_ids(passages):
    case = next(c for c in CASES if c["id"] == "Q25")
    changed = [
        replace(p, id=f"X{i}", text=p.text.replace("2 წელია", "3 წელია"))
        for i, p in enumerate(passages)
    ]
    result = Answerer(BM25Index(changed)).answer(case["text"])
    assert result["status"] == "answered"
    assert "3-წლიან" in result["composition"]["conclusion"]
    assert all(p.startswith("X") for p in result["evidence_passage_ids"])


def test_period_comparison_does_not_add_durations_or_compute_a_deadline(passages):
    case = next(c for c in CASES if c["id"] == "Q23")
    result = Answerer(BM25Index(passages)).answer(case["text"])
    assert result["composition"]["kind"] == "scoped_comparison"
    assert "4 თვე" not in result["composition"]["conclusion"]
    assert "არ ითვლის" in result["composition"]["conclusion"]


@pytest.mark.parametrize(
    "text",
    [
        "რისკი ყოველთვის გადადის მომხმარებლისთვის გადაცემისას?",
        "როდის გადადის რისკი გადამზიდავისთვის მიწოდებისას?",
        "რამდენია პენსია და რამდენია ინფორმაციის მიწოდების ვადა?",
    ],
)
def test_missing_scope_or_unsupported_question_never_receives_a_composition(
    passages, text
):
    result = Answerer(BM25Index(passages)).answer(text)
    assert result["status"] != "answered" and result["composition"] is None
