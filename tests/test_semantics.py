"""Evaluate local cues with explicitly supplied predicate scopes."""

from pathlib import Path

import pytest

from ufleba_lens.corpus import load_corpus
from ufleba_lens.semantics import analyze_statement


@pytest.mark.parametrize(
    ("tokens", "polarity", "modality"),
    [
        (("არ", "მომითხოვია"), "negative", "unmarked"),
        (("ვერ", "მივიღე"), "negative", "inability"),
        (("ნუ", "გამოგზავნით"), "negative", "prohibition"),
        (("უნდა", "დაადასტუროს"), "unmarked", "necessity"),
    ],
)
def test_supported_preverbal_cues(tokens, polarity, modality):
    result = analyze_statement(tokens, predicate_index=1)
    assert result.status == "resolved"
    assert (result.polarity, result.modality) == (polarity, modality)
    assert result.predicate == tokens[1]
    assert result.cues == tokens[:1]


@pytest.mark.parametrize("prefix", [("არ", "უნდა"), ("არ", "არ")])
def test_multiple_markers_do_not_force_a_scope_or_double_negation_reading(prefix):
    result = analyze_statement((*prefix, "დაადასტუროს"), predicate_index=2)
    assert result.status == "ambiguous"
    assert result.polarity == result.modality == "undetermined"
    assert result.cues == prefix


def test_unmarked_future_is_not_labelled_a_completed_fact():
    result = analyze_statement(("ხვალ", "გამოგიგზავნით"), predicate_index=1)
    assert result.polarity == result.modality == "unmarked"
    assert "factuality" in result.explanations[0]


def test_lexical_unda_as_predicate_is_not_automatically_an_obligation():
    result = analyze_statement(("მას", "უნდა", "ნივთი"), predicate_index=1)
    assert result.modality == "unmarked"
    assert result.cues == ()


def test_marker_outside_supported_preverbal_scope_is_not_attached():
    result = analyze_statement(("მივიღე", "არ"), predicate_index=0)
    assert result.cues == ()


@pytest.mark.parametrize(
    ("sentence_id", "start", "predicate", "polarity", "modality"),
    [
        ("C16", "ნივთი", "მიმიღია", "negative", "unmarked"),
        ("C25", "შეკვეთის", "მომითხოვია", "negative", "unmarked"),
        ("C15", "პასუხი", "მივიღე", "negative", "inability"),
        ("L06", "დაუყოვნებლივ", "დაადასტუროს", "unmarked", "necessity"),
    ],
)
def test_corpus_cues_are_attached_with_supplied_clause_scope(
    sentence_id, start, predicate, polarity, modality
):
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    sentence = next(s for s in corpus["sentences"] if s["id"] == sentence_id)
    tokens = [t["form"] for t in sentence["tokens"]]
    scope = tokens[tokens.index(start) : tokens.index(predicate) + 1]
    result = analyze_statement(scope, predicate_index=len(scope) - 1)
    assert result.status == "resolved"
    assert (result.polarity, result.modality) == (polarity, modality)


@pytest.mark.parametrize("index", [True, -1, 2])
def test_scope_requires_a_real_predicate_index(index):
    with pytest.raises(ValueError, match="predicate_index"):
        analyze_statement(("არ", "მომითხოვია"), predicate_index=index)
