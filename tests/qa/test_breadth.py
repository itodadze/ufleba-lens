"""Broad development examples plus source, scope and morphology invariants."""

import json
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.qa_broadening import evaluate
from ufleba_lens.qa.concepts import ConceptNormalizer
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.qa.question import interpret
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.models import SearchHit
from ufleba_lens.retrieval.passages import load_passages

DEVELOPMENT = json.loads((PROJECT_ROOT / "data/qa/broad_development.json").read_text())[
    "questions"
]


@pytest.fixture(scope="module")
def passages():
    return load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )


@pytest.fixture(scope="module")
def answerer(passages):
    return Answerer(BM25Index(passages))


@pytest.mark.parametrize("case", DEVELOPMENT, ids=lambda c: c["id"])
def test_broad_development_sources_facts_and_abstentions(answerer, case):
    row = evaluate(answerer, [case])["questions"][0]
    assert row["matched"], (
        row["actual_status"],
        row["actual_facts"],
        row["actual_passage_ids"],
    )


@pytest.mark.parametrize(
    "text",
    [
        "სალამი, ონლაინ ნაყიდი ტელეფონი გატეხილია. რა უფლებები მაქვს?",
        "ონლაინ მაღაზიამ უხარისხო პროდუქტი გამომიგზავნა. როგორ დავიცვა ჩემი უფლებები?",
        "ინტერნეტით ნაყიდი პროდუქტი არ მუშაობს. რა შემიძლია მოვთხოვო გამყიდველს?",
    ],
)
def test_informal_defect_questions_retrieve_remedies_not_telephone_numbers(
    answerer, text
):
    result = answerer.answer(text)
    assert result["status"] == "answered"
    assert result["evidence_passage_ids"] == ["P003"]
    assert result["answer_kind"] == "extractive"


def test_causal_question_needs_a_causal_source_not_just_a_refund_quote(answerer):
    result = answerer.answer(
        "რატომ ჯდება ამანათის უკან გაგზავნა ინტერნეტმაღაზიისთვის ძვირი?"
    )
    assert result["evidence_passage_ids"] == ["P038"]


def test_normalizer_distinguishes_consent_money_and_comparative_quantity():
    normalizer = ConceptNormalizer()
    assert "money" not in normalizer("თანხმობა")
    assert "money" in normalizer("თანხის დაბრუნება")
    assert "defect" not in normalizer("ნაკლები რაოდენობა")
    assert "defect" in normalizer("დაზიანებული ნივთების ნაკლები რაოდენობა")
    assert "rights" not in normalizer("უფლებრივი ნაკლი")


def test_requested_field_does_not_come_from_an_introductory_situation():
    normalizer = ConceptNormalizer()
    assert (
        interpret(
            "საქონელი დამატებით ვადაშიც არ მოვიდა. რა უფლება მაქვს?", normalizer
        ).field
        == "description"
    )
    assert interpret("ვადის საწყისი მომენტი რა არის?", normalizer).field == "start"


def test_broad_extraction_uses_changed_sources_and_never_stored_answers(passages):
    changed = [
        replace(p, text="საქონლის შეკეთება მომხმარებლის პირველი რიგის უფლებაა.")
        if p.id == "P003"
        else p
        for p in passages
    ]
    result = Answerer(BM25Index(changed)).answer(
        "დაზიანებული ნივთის გამო რა შემიძლია მოვითხოვო?"
    )
    assert result["evidence_passage_ids"] == ["P003"]
    assert result["parts"][0]["answer"] == next(
        p.text for p in changed if p.id == "P003"
    )
    assert "შეცვლა" not in result["parts"][0]["answer"]


def test_broad_extraction_does_not_depend_on_source_identifiers(passages):
    renamed = [replace(p, id=f"renamed-{i}") for i, p in enumerate(passages)]
    result = Answerer(BM25Index(renamed)).answer("რა არის კომერციული გარანტია?")
    assert result["status"] == "answered"
    assert all(i.startswith("renamed-") for i in result["evidence_passage_ids"])
    assert result["parts"][0]["evidence"][0]["passage"]["title"] in {
        p.title for p in passages if p.id in {"P001", "P042"}
    }


def test_generic_evidence_cannot_bypass_the_injected_retriever(passages):
    class WrongRetriever:
        def __init__(self):
            self.passages = passages

        def search(self, query, *, limit):
            return (SearchHit(passages[1], 1),)

    result = Answerer(WrongRetriever()).answer("რა არის კომერციული გარანტია?")
    assert result["status"] == "unsupported"
    assert not result["evidence_passage_ids"]


def test_missing_comparison_source_is_visible_as_partial_evidence(passages):
    filtered = [p for p in passages if p.id != "P007"]
    question = next(c["text"] for c in DEVELOPMENT if c["id"] == "D33")
    result = Answerer(BM25Index(filtered)).answer(question)
    assert result["status"] == "partial"
    assert result["parts"][0]["status"] == "partial_evidence"
    assert "fact:refund_days" in result["parts"][0]["missing_required_concepts"]
    assert result["composition"] is None


@pytest.mark.parametrize(
    "text",
    [
        "რა სანქცია ემუქრება მაღაზიას, რომელმაც ჩემი ფოტო რეკლამაში გამოიყენა?",
        "ნაკლიანი პროდუქტის შეკეთების ნაცვლად ფული რა შემთხვევაში შემიძლია მოვითხოვო?",
    ],
)
def test_missing_legal_consequences_do_not_become_nearby_quoted_answers(answerer, text):
    result = answerer.answer(text)
    assert result["status"] == "unsupported"
    assert not result["evidence_passage_ids"]


def test_a_conditional_source_does_not_answer_an_all_cases_generalization(answerer):
    result = answerer.answer(
        "დაზიანებულ საქონელზე ნებისმიერ შემთხვევაში დაბრუნების ერთი წესი ვრცელდება?"
    )
    assert result["status"] == "unsupported"
    assert not result["evidence_passage_ids"]
