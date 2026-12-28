import json
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.qa.facts import extract_facts
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.models import SearchHit
from ufleba_lens.retrieval.passages import load_passages

BOOK = json.loads((PROJECT_ROOT / "data/qa/checks.json").read_text())


@pytest.fixture(scope="module")
def passages():
    return load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )


@pytest.fixture(scope="module")
def answerer(passages):
    return Answerer(BM25Index(passages))


@pytest.mark.parametrize("case", BOOK["questions"], ids=lambda c: c["id"])
def test_reviewed_question_answers_values_and_all_required_sources(answerer, case):
    result = answerer.answer(case["text"])
    assert result["status"] == case["status"]
    actual = {
        p["relation"]: p["value"] for p in result["parts"] if p["status"] == "resolved"
    }
    assert actual == case["facts"]
    assert set(result["evidence_passage_ids"]) == set(case["passage_ids"])
    for part in result["parts"]:
        if part["status"] != "resolved":
            assert part["answer"] is None and part["evidence"] == []
        for evidence in part["evidence"]:
            assert (
                evidence["quote"]
                == evidence["passage"]["text"][evidence["start"] : evidence["end"]]
            )
            assert evidence["passage"]["context"]
            assert evidence["passage"]["source"]["url"].startswith("https://")


@pytest.mark.parametrize("case", BOOK["statements"], ids=lambda c: c["id"])
def test_reviewed_three_valued_statement_checks(answerer, case):
    result = answerer.verify(case["text"])
    assert result["truth"] == case["truth"]
    assert set(result["evidence_passage_ids"]) == set(case["passage_ids"])


@pytest.mark.parametrize("missing", ["P017", "P018", "P019"])
def test_multi_hop_conclusion_requires_every_premise(passages, missing):
    text = next(c["text"] for c in BOOK["questions"] if c["id"] == "Q12")
    complete = Answerer(BM25Index(passages)).answer(text)
    assert (
        complete["composition"]["rule"]
        == "consent_scope_specialization_and_conjunction"
    )
    assert len(complete["evidence_passage_ids"]) == 3
    result = Answerer(BM25Index([p for p in passages if p.id != missing])).answer(text)
    assert result["status"] == "partial"
    assert result["composition"] is None
    assert missing not in result["evidence_passage_ids"]


def test_canonical_hops_retrieve_independently_and_never_fall_back_to_all_passages(
    passages,
):
    class WrongRetriever:
        def __init__(self):
            self.passages, self.queries = passages, []

        def search(self, query, *, limit):
            self.queries.append(query)
            return (SearchHit(passages[1], 1),)

    retriever = WrongRetriever()
    result = Answerer(retriever).answer(BOOK["questions"][6]["text"])
    assert result["status"] == "insufficient_evidence"
    assert len(set(retriever.queries)) == 2
    assert not result["evidence_passage_ids"]


def test_quantity_is_extracted_from_the_quote_not_from_question_or_template(passages):
    changed = [
        replace(p, text=p.text.replace("14 დღის", "21 დღის")) if p.id == "P006" else p
        for p in passages
    ]
    answerer = Answerer(BM25Index(changed))
    question = "დისტანციური შეძენიდან გასვლის ვადა რამდენია?"
    result = answerer.answer(question)
    assert result["parts"][0]["value"] == 21
    assert "21" in result["parts"][0]["answer"]
    assert (
        answerer.verify("დისტანციური შეძენიდან გასვლის ვადა 14 დღეა.")["truth"]
        == "contradicted"
    )


def test_conflicting_quantities_abstain_instead_of_choosing_the_first(passages):
    original = next(p for p in passages if p.id == "P006")
    conflict = replace(
        original, id="P021", text=original.text.replace("14 დღის", "21 დღის")
    )
    result = Answerer(BM25Index([original, conflict])).answer(
        "დისტანციური შეძენიდან გასვლის ვადა რამდენია?"
    )
    assert result["status"] == "insufficient_evidence"
    assert result["parts"][0]["status"] == "conflicting_evidence"
    assert not result["evidence_passage_ids"]


def test_marketing_scope_needs_reviewed_context_and_is_not_inferred_from_generic_fee_text(
    passages,
):
    passage = next(p for p in passages if p.id == "P019")
    assert extract_facts([passage], "marketing_fee")
    assert not extract_facts(
        [replace(passage, context="Unspecified consent setting")], "marketing_fee"
    )


def test_extraction_is_independent_of_passage_identifiers(passages):
    renamed = [replace(p, id=f"R{i}") for i, p in enumerate(passages)]
    result = Answerer(BM25Index(renamed)).answer(BOOK["questions"][6]["text"])
    assert result["status"] == "answered"
    assert {p["relation"]: p["value"] for p in result["parts"]} == BOOK["questions"][6][
        "facts"
    ]
    assert all(i.startswith("R") for i in result["evidence_passage_ids"])


@pytest.mark.parametrize(
    "text",
    [
        "პირდაპირი მარკეტინგისთვის თანხმობა აუცილებელია მხოლოდ 500 ლარზე მეტი შენაძენისთვის.",
        "პირდაპირი მარკეტინგისთვის თანხმობა აუცილებელია, თუმცა მისი გამოხმობა ფასიანია.",
        "დისტანციური შეძენიდან გასვლის ვადა მინიმუმ 14 დღეა.",
        "საქონლის მიწოდება ყოველთვის 30 დღეში ხდება.",
    ],
)
def test_unparsed_qualifiers_do_not_become_verified_claims(answerer, text):
    assert answerer.verify(text)["truth"] == "unknown"


@pytest.mark.parametrize(
    "text",
    [
        "კანონისმიერი გარანტიის ხანგრძლივობა არ არის 2 წელი.",
        "კანონისმიერი გარანტიის ხანგრძლივობა 2 წელი არ არის.",
    ],
)
def test_numeric_copula_negation_is_not_discarded(answerer, text):
    assert answerer.verify(text)["truth"] == "contradicted"


@pytest.mark.parametrize(
    "text",
    [
        "როდის უნდა მოხდეს ელექტრონული შეკვეთის გაუქმების დადასტურება?",
        "რამდენია ელექტრონულ შეკვეთაში შეცდომის გამოსწორების საფასური?",
        "მაღაზიამ გუშინ ელექტრონული შეკვეთის მიღება დაადასტურა?",
        "თუ ხელშეკრულებაში 10 დღე წერია, საქონლის მიწოდების ვადა რამდენია?",
        "14 დღის გასვლის შემდეგაც შემიძლია დისტანციურად შეძენილი საქონლის დაბრუნება?",
    ],
)
def test_different_events_and_individual_case_application_require_abstention(
    answerer, text
):
    assert answerer.answer(text)["status"] == "unsupported"


@pytest.mark.parametrize(
    "text,relation,expected",
    [
        ("თანხმობა საჭიროა პირდაპირი მარკეტინგისთვის?", "marketing_consent", True),
        (
            "სარეკლამო მიზნით მონაცემებს ამუშავებენ. აუცილებელია ჩემი თანხმობა?",
            "marketing_consent",
            True,
        ),
        ("უფასოა მარკეტინგის თანხმობის გამოხმობა?", "marketing_fee", False),
        (
            "თანხმობის გაუქმება პირდაპირი მარკეტინგისთვის უფასოა?",
            "marketing_fee",
            False,
        ),
    ],
)
def test_additional_question_word_orders_and_phrasing(
    answerer, text, relation, expected
):
    result = answerer.answer(text)
    assert result["status"] == "answered"
    assert result["parts"][0]["relation"] == relation
    assert result["parts"][0]["value"] is expected


def test_negated_framing_does_not_assert_the_embedded_proposition(passages):
    passage = next(p for p in passages if p.id == "P016")
    framed = replace(passage, text="არ არის მართალი, რომ " + passage.text)
    assert not extract_facts([framed], "marketing_consent")


def test_invalid_inputs_and_limits_are_rejected(answerer):
    with pytest.raises(TypeError):
        answerer.answer(None)
    with pytest.raises(ValueError, match="1500"):
        answerer.answer("ა" * 1501)
    with pytest.raises(ValueError, match="positive"):
        Answerer(None, limit=True)
    assert answerer.answer(" ")["status"] == "unsupported"


def test_distance_withdrawal_is_not_confused_with_defect_cancellation(answerer):
    text = "დისტანციურად შეძენილ საქონელს უმნიშვნელო ნაკლი აქვს. შემიძლია 14 დღეში უარი ვთქვა?"
    assert answerer.answer(text)["status"] == "unsupported"


def test_outer_prose_negation_is_not_discarded(answerer):
    assert (
        answerer.verify(
            "არ არის მართალი, რომ კომერციული გარანტია არ ანაცვლებს კანონისმიერ გარანტიას."
        )["truth"]
        == "unknown"
    )
