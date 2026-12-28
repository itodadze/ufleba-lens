"""Complementary coverage, exact quotations and explicit budget limits."""

from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.summarization.extractive import summarize


@pytest.fixture(scope="module")
def base():
    return load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )[0]


def inputs(base, texts):
    return [replace(base, id=f"T{i}", title="", text=t) for i, t in enumerate(texts)]


def test_lower_overlap_passage_can_supply_a_missing_query_aspect(base):
    passages = inputs(
        base,
        [
            "თანხმობა აუცილებელია.",
            "გამოხმობა ნებადართულია.",
            "თანხმობა ფორმა წერილობითია.",
            "ამინდი ნათელია.",
        ],
    )
    result = summarize(passages, query="თანხმობა გამოხმობა ფორმა", target_sentences=2)
    assert [p.id for p in result.passages] == ["T1", "T2"]
    assert result.text == "გამოხმობა ნებადართულია. თანხმობა ფორმა წერილობითია."


def test_a_narrow_complete_query_is_not_padded_with_shared_generic_words(base):
    passages = inputs(
        base,
        [
            "საქონელი მიწოდება ვადა 30 დღე.",
            "საქონელი მიწოდება დაზიანდა.",
            "საქონელი ღირებულება.",
        ],
    )
    result = summarize(passages, query="საქონელი მიწოდება ვადა", target_sentences=4)
    assert [p.id for p in result.passages] == ["T0"]


def test_omitted_complement_is_visible_at_a_small_budget(base):
    passages = inputs(base, ["თანხმობა ფორმა წერილობითია.", "გამოხმობა ნებადართულია."])
    result = summarize(passages, query="თანხმობა ფორმა გამოხმობა", target_sentences=1)
    assert result.omitted_passage_ids == ("T1",)
    assert "გამოხმობა" in result.uncovered_query_terms
    assert not result.budget_exceeded


def test_a_large_first_group_stays_whole_and_reports_the_overrun(base):
    passages = inputs(
        base,
        [
            "თანხმობა აუცილებელია. თუ იგი გამოხმობილია, დამუშავება წყდება.",
            "მიწოდება შეფერხდა.",
        ],
    )
    result = summarize(passages, query="თანხმობა გამოხმობილია", target_sentences=1)
    assert result.text == passages[0].text
    assert result.budget_exceeded and len(result.sentences) == 2
    for s in result.sentences:
        assert passages[0].text[s.start : s.end] == s.text


def test_later_groups_cannot_silently_overrun_the_remaining_budget(base):
    passages = inputs(
        base,
        [
            "თანხმობა ფორმა მიღებულია.",
            "გამოხმობა ნებადართულია. თუ პირობა დაცულია, საფასური არ წესდება.",
        ],
    )
    result = summarize(passages, query="თანხმობა ფორმა გამოხმობა", target_sentences=2)
    assert [p.id for p in result.passages] == ["T0"]
    assert result.omitted_passage_ids == ("T1",)
    assert not result.budget_exceeded


def test_exact_duplicates_do_not_consume_the_complement_budget(base):
    passages = inputs(
        base,
        [
            "თანხმობა ფორმა მიღებულია.",
            "თანხმობა ფორმა მიღებულია.",
            "გამოხმობა საფასური აკრძალულია.",
        ],
    )
    result = summarize(
        passages, query="თანხმობა ფორმა გამოხმობა საფასური", target_sentences=2
    )
    assert len(result.sentences) == 2
    assert result.text.count("თანხმობა ფორმა მიღებულია.") == 1
    assert any(p.id == "T2" for p in result.passages)


def test_selection_does_not_depend_on_passage_ids(base):
    passages = inputs(base, ["თანხმობა ფორმა მიღებულია.", "გამოხმობა ნებადართულია."])
    first = summarize(passages, query="თანხმობა ფორმა გამოხმობა", target_sentences=2)
    second = summarize(
        [replace(p, id=f"arbitrary-{i}") for i, p in enumerate(passages)],
        query="თანხმობა ფორმა გამოხმობა",
        target_sentences=2,
    )
    assert first.text == second.text


def test_low_overlap_review_is_distinct_from_a_full_budget(base):
    passages = inputs(
        base,
        [
            "თანხმობა ფორმა მიღებულია.",
            "თანხმობა საფასური აკრძალულია.",
            "მიწოდება ამანათი.",
        ],
    )
    result = summarize(
        passages, query="თანხმობა ფორმა მიღებულია საფასური უფლება", target_sentences=5
    )
    assert result.coverage_status == "uncertain_relevance"
    assert result.uncovered_query_terms
    assert len(result.sentences) < result.target_sentences
