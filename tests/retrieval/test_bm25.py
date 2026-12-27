"""Independent score calculations and ranking invariants."""

import math
from dataclasses import replace

import pytest

from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import Passage, Source


def passage(identifier, text, title=""):
    source = Source(
        "TEST",
        "ტესტი",
        "Tests",
        "https://example.org",
        "educational",
        "2026-12-24",
        None,
    )
    return Passage(
        identifier,
        title,
        "guarantees",
        text,
        source,
        ("Fixture",),
        ("TEST",),
        "Not legal evidence.",
    )


def test_bm25_matches_an_independently_calculated_score():
    index = BM25Index([passage("P001", "ალფა ალფა ბეტა"), passage("P002", "ბეტა")])
    (hit,) = index.search("ალფა")
    expected = math.log(2) * (2 * 2.2) / (2 + 1.2 * (0.25 + 0.75 * 3 / 2))
    assert hit.score == pytest.approx(expected)
    assert hit.passage.id == "P001" and hit.matched_terms == ("ალფა",)


def test_length_normalization_prefers_a_shorter_matching_passage():
    index = BM25Index(
        [passage("P001", "გარანტია სხვა სხვა სხვა სხვა"), passage("P002", "გარანტია")]
    )
    assert [h.passage.id for h in index.search("გარანტია")] == ["P002", "P001"]


def test_term_frequency_saturates_and_rare_words_have_more_weight():
    index = BM25Index(
        [
            passage("P001", "ხშირი იშვიათი"),
            passage("P002", "ხშირი ხშირი ხშირი"),
            passage("P003", "ხშირი"),
        ],
        b=0,
    )
    rare = index.search("იშვიათი")[0].score
    common = {h.passage.id: h.score for h in index.search("ხშირი")}
    assert rare > common["P001"]
    assert common["P001"] < common["P002"] < common["P001"] * 3


def test_scores_for_multiple_query_terms_add_without_query_repetition_boost():
    index = BM25Index([passage("P001", "ალფა ბეტა"), passage("P002", "ბეტა")])
    combined = index.search("ალფა ბეტა")[0]
    assert combined.score == pytest.approx(
        index.search("ალფა")[0].score
        + next(h.score for h in index.search("ბეტა") if h.passage.id == "P001")
    )
    assert index.search("ალფა ალფა ბეტა") == index.search("ალფა ბეტა")


def test_scores_stay_positive_even_for_a_term_in_every_passage():
    index = BM25Index([passage("P001", "გარანტია"), passage("P002", "გარანტია")])
    assert all(h.score > 0 for h in index.search("გარანტია"))


def test_ties_are_deterministic_and_limits_do_not_change_scores():
    documents = [passage("P002", "გარანტია"), passage("P001", "გარანტია")]
    index = BM25Index(documents)
    assert [h.passage.id for h in index.search("გარანტია")] == ["P001", "P002"]
    assert index.search("გარანტია", limit=1) == index.search("გარანტია")[:1]
    assert index.search("გარანტია") == BM25Index(reversed(documents)).search("გარანტია")


@pytest.mark.parametrize("query", ["", " ", "?!…", "და ან შესახებ", "გალაქტიკა"])
def test_empty_or_unmatched_queries_return_no_arbitrary_hits(query):
    assert not BM25Index([passage("P001", "გარანტია")]).search(query)


def test_only_titles_and_quotes_are_indexed_and_hits_keep_sources():
    document = replace(
        passage("P001", "საქონელი", title="გარანტია"), context="კონტექსტი"
    )
    index = BM25Index([document])
    assert index.search("გარანტია")[0].passage == document
    assert not index.search("კონტექსტი")
    payload = index.search("გარანტია")[0].to_dict()
    assert payload["passage"]["text"] == "საქონელი"
    assert payload["passage"]["source"]["url"] == document.source.url
    assert payload["passage"]["context"] == "კონტექსტი"


@pytest.mark.parametrize(
    "option,value",
    [
        ("k1", 0),
        ("k1", -1),
        ("k1", float("nan")),
        ("k1", True),
        ("b", -0.1),
        ("b", 1.1),
        ("b", float("inf")),
        ("b", False),
    ],
)
def test_invalid_parameters_fail_clearly(option, value):
    with pytest.raises(ValueError):
        BM25Index([passage("P001", "გარანტია")], **{option: value})


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limits_are_rejected(limit):
    with pytest.raises(ValueError):
        BM25Index([passage("P001", "გარანტია")]).search("გარანტია", limit=limit)


def test_empty_index_duplicate_ids_and_all_stop_words_fail_clearly():
    for documents in [
        [],
        [passage("P001", "გარანტია"), passage("P001", "საქონელი")],
        [passage("P001", "და ან")],
    ]:
        with pytest.raises(ValueError):
            BM25Index(documents)
