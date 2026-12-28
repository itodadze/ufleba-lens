"""Independent small examples verify Unicode overlap, multiplicity and order."""

import pytest

from ufleba_lens.evaluation.metrics import (
    precision_recall_f1,
    rouge_scores,
    rouge_tokens,
)


def test_georgian_is_preserved_and_punctuation_is_ignored():
    assert rouge_tokens("ნივთი, თანხა — 14 დღე!") == ["ნივთი", "თანხა", "14", "დღე"]
    assert rouge_scores("ნივთი თანხა.", "ნივთი, თანხა!")["rouge1"]["f1"] == 1


def test_overlap_is_clipped_and_lcs_penalizes_reordering():
    scores = rouge_scores("თანხა ნივთი ნივთი", "ნივთი თანხა")
    assert scores["rouge1"] == {
        "tp": 2,
        "fp": 1,
        "fn": 0,
        "precision": 0.6667,
        "recall": 1.0,
        "f1": 0.8,
    }
    assert scores["rougeL"]["tp"] == 1
    assert scores["rougeL"]["f1"] == 0.4


def test_empty_output_receives_zero_and_empty_reference_is_rejected():
    assert rouge_scores("", "შეკვეთა")["rougeL"]["f1"] == 0
    with pytest.raises(ValueError):
        rouge_scores("ნივთი", "...")


def test_lcs_handles_noncontiguous_matches_and_unicode_normalization():
    assert rouge_scores("ა სხვა ბ სხვა გ", "ა ბ გ")["rougeL"]["tp"] == 3
    assert rouge_scores("Café", "CAFE\u0301")["rouge1"]["f1"] == 1


@pytest.mark.parametrize("counts", [(-1, 0, 0), (True, 0, 0), (1.1, 0, 0)])
def test_confusion_counts_cannot_be_negative_or_noninteger(counts):
    with pytest.raises(ValueError):
        precision_recall_f1(*counts)


def test_undefined_denominators_do_not_create_perfect_scores():
    assert precision_recall_f1(0, 0, 0)["f1"] == 0
    assert precision_recall_f1(2, 1, 2)["f1"] == 0.5714
