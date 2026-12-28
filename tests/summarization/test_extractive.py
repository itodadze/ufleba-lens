import json
import math
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.summarization.extractive import summarize


@pytest.fixture(scope="module")
def passages():
    return load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )


def examples(base, texts):
    return tuple(replace(base, id=f"X{i}", text=t) for i, t in enumerate(texts))


def test_textrank_selects_the_central_sentence_without_a_query(passages):
    inputs = examples(
        passages[0],
        [
            "თანხა საქონელი.",
            "თანხა საქონელი მოვაჭრე გარანტია.",
            "მოვაჭრე გარანტია.",
            "მუსიკა.",
        ],
    )
    result = summarize(inputs, target_sentences=1)
    assert [s.passage_id for s in result.sentences] == ["X1"]
    assert math.isfinite(result.sentences[0].score)


def test_query_focus_can_select_an_isolated_relevant_sentence(passages):
    inputs = examples(
        passages[0],
        [
            "თანხა საქონელი.",
            "თანხა საქონელი მოვაჭრე გარანტია.",
            "მოვაჭრე გარანტია.",
            "მუსიკა.",
        ],
    )
    result = summarize(inputs, query="მუსიკა", target_sentences=1)
    assert result.text == "მუსიკა."


def test_disconnected_sentences_and_unknown_query_are_deterministic(passages):
    inputs = examples(passages[0], ["თანხა.", "საქონელი.", "გარანტია."])
    a = summarize(inputs, query="გალაქტიკა", target_sentences=2)
    b = summarize(inputs, target_sentences=2)
    assert a == b
    assert [s.passage_id for s in a.sentences] == ["X0", "X1"]
    assert all(math.isfinite(s.score) and s.score > 0 for s in a.sentences)


def test_repetition_is_removed_without_merging_different_rules(passages):
    inputs = examples(
        passages[0],
        [
            "თანხა 14 დღეში დაბრუნდება.",
            "თანხა 14 დღეში დაბრუნდება.",
            "თანხა 30 დღეში დაბრუნდება.",
            "თანხა არ დაბრუნდება.",
        ],
    )
    result = summarize(inputs, target_sentences=10)
    assert [s.text for s in result.sentences] == [inputs[i].text for i in (0, 2, 3)]
    assert len(result.passages) == 3
    assert result.candidate_sentences == 3


def test_related_sentences_remain_in_original_order_even_above_target(passages):
    inputs = [p for p in passages if p.id == "P006"]
    result = summarize(inputs, query="ვადის ათვლა", target_sentences=1)
    assert len(result.sentences) == 2
    assert result.text == inputs[0].text
    assert "14 დღის" in result.text and "ნივთის ჩაბარებიდან" in result.text
    assert result.passages[0].context == inputs[0].context


@pytest.mark.parametrize(
    "identifier",
    [
        p["id"]
        for p in json.loads(
            (PROJECT_ROOT / "data/retrieval/passages.json").read_text()
        )["passages"]
    ],
)
def test_every_curated_passage_preserves_quotes_context_and_provenance(
    passages, identifier
):
    passage = next(p for p in passages if p.id == identifier)
    before = passage.text
    result = summarize([passage], target_sentences=1)
    assert result.text == passage.text == before
    assert result.passages == (passage,)
    for sentence in result.sentences:
        assert sentence.passage_id == passage.id
        assert passage.text[sentence.start : sentence.end] == sentence.text
        assert math.isfinite(sentence.score)
    payload = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))
    assert payload["passages"][0]["context"] == passage.context
    assert payload["passages"][0]["source"]["url"] == passage.source.url
    assert payload["status"] == "summarized"


@pytest.mark.parametrize(
    "ids,query,expected",
    [
        (["P002", "P001", "P020"], "კომერციული გარანტია", "P001"),
        (["P001", "P004", "P008"], "6 თვის შემდეგ", "P004"),
        (["P007", "P006", "P008"], "14 დღის ვადის ათვლა", "P006"),
        (["P006", "P007", "P020"], "მიტანის ხარჯის ჩათვლით გადახდილი თანხა", "P007"),
        (["P006", "P008", "P012"], "30 კალენდარული", "P008"),
        (["P017", "P018", "P019"], "თანხმობა იმავე ფორმით", "P018"),
        (["P004", "P008", "P009", "P012"], "საქონლის მიწოდების ვადა", "P008"),
    ],
)
def test_authored_domain_checks_select_the_expected_evidence_group(
    passages, ids, query, expected
):
    by_id = {p.id: p for p in passages}
    result = summarize([by_id[i] for i in ids], query=query, target_sentences=1)
    assert [p.id for p in result.passages] == [expected]
    assert result.text == by_id[expected].text


def test_empty_evidence_produces_no_claims_or_sources():
    result = summarize([], query="კომერციული გარანტია")
    assert result.status == "insufficient_evidence"
    assert result.text == "" and result.sentences == result.passages == ()


def test_summary_is_not_padded_with_less_relevant_passages(passages):
    result = summarize(passages, query="საქონლის მიწოდების ვადა", target_sentences=3)
    assert [p.id for p in result.passages] == ["P008"]
    assert len(result.sentences) == 1
    assert result.sentences[0].query_coverage == 1


def test_punctuation_only_evidence_does_not_produce_a_summary(passages):
    assert not summarize(examples(passages[0], ["?!"])).sentences


@pytest.mark.parametrize("target", [0, -1, 1.5, True])
def test_invalid_target_is_rejected(target):
    with pytest.raises(ValueError, match="positive integer"):
        summarize([], target_sentences=target)


def test_duplicate_identifiers_and_incorrect_inputs_are_rejected(passages):
    with pytest.raises(ValueError, match="unique"):
        summarize([passages[0], passages[0]])
    with pytest.raises(TypeError, match="Passage"):
        summarize(["უცნობი ტექსტი"])
    with pytest.raises(TypeError, match="query"):
        summarize([], query=None)


def test_an_injected_lemma_tokenizer_connects_inflected_words(passages):
    inputs = examples(passages[0], ["საქონელი.", "თანხა."])

    class Tokenizer:
        mode = "test_lemmas"

        def __call__(self, text):
            return ("საქონელი",) if "საქონ" in text else ("თანხა",)

    result = summarize(
        inputs, query="საქონლის", target_sentences=1, tokenizer=Tokenizer()
    )
    assert result.text == "საქონელი."
    assert result.normalization == "test_lemmas"
