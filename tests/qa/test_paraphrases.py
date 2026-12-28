"""Use development examples only; validation predictions are a separate run."""

import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.qa import load_checks
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.qa.language import plan_question
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages

DEVELOPMENT = json.loads((PROJECT_ROOT / "data/qa/paraphrases.json").read_text())


@pytest.fixture(scope="module")
def answerer():
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    load_checks(PROJECT_ROOT / "data/qa/paraphrases.json", {p.id for p in passages})
    return Answerer(BM25Index(passages))


@pytest.mark.parametrize("case", DEVELOPMENT["questions"], ids=lambda c: c["id"])
def test_development_paraphrases_and_nearby_controls(answerer, case):
    result = answerer.answer(case["text"])
    facts = {
        p["relation"]: p["value"] for p in result["parts"] if p["status"] == "resolved"
    }
    assert result["status"] == case["status"]
    assert facts == case["facts"]
    assert set(result["evidence_passage_ids"]) == set(case["passage_ids"])


def test_unknown_coordinated_request_is_preserved(answerer):
    result = answerer.answer(
        "ინტერნეტით ნაყიდი საქონლის დაბრუნების ვადა რამდენია და ამანათის წონა რამდენია?"
    )
    assert result["status"] == "partial"
    assert [p["status"] for p in result["parts"]] == ["resolved", "unsupported"]


def test_context_keeps_the_out_of_scope_qualifier(answerer):
    result = answerer.answer(
        "სამედიცინო დაზღვევა დისტანციურად ვიყიდე; უკან დაბრუნების ვადა მაინტერესებს?"
    )
    assert result["status"] == "unsupported"
    assert not result["evidence_passage_ids"]


def test_retrieved_quote_supplies_the_answer_not_the_paraphrase(answerer):
    # A false quantity in the question must never become an extracted value.
    result = answerer.answer("ინტერნეტში ნაყიდი ნივთის დაბრუნების ვადა 99 დღეა?")
    assert result["parts"][0]["value"] == 14
    assert result["parts"][0]["evidence"]


def test_period_question_keeps_one_request_after_purchase_context():
    result = plan_question(
        "საქონელი ინტერნეტში ვიყიდე; უკან დაბრუნების ვადა როდიდან აითვლება?"
    )
    assert [r.relation for r in result.requests] == ["withdrawal_start"]
