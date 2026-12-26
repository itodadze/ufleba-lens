"""Context changes candidate preferences without memorizing error->answer pairs."""

import math

import pytest

from ufleba_lens.spelling.language_model import NgramModel


def test_seen_context_prefers_the_observed_word_and_scores_unknowns():
    model = NgramModel(
        [["მივიღე", "დაზიანებული", "ნივთი"]] * 8
        + [["გადავიხადე", "სრული", "თანხა"]] * 8
    )
    assert model.replacement_gain(["მივიღე", "სრული", "ნივთი"], 1, "დაზიანებული") > 0
    assert math.isfinite(model.score(["უცნობი", "სიტყვა"]))
    assert model.probability("ნივთი", ["დაზიანებული"]) > model.probability(
        "თანხა", ["დაზიანებული"]
    )


def test_empty_model_is_smoothed_and_probabilities_sum_to_one():
    model = NgramModel()
    assert model.probability("რაღაც") > 0
    assert sum(model.probability(w) for w in model.vocabulary) == pytest.approx(1)
    assert NgramModel([["ნივთი"]]).sentences == 1
    with pytest.raises(ValueError):
        NgramModel(alpha=0)


def test_local_trigram_gain_equals_full_sentence_rescoring():
    words = ["მოვაჭრემ", "მიაწოდა", "მომხმარებელს", "დაზიანებული", "ნივთი", "."]
    model = NgramModel(
        [words, ["მოვაჭრემ", "მიაწოდა", "მყიდველს", "ახალი", "ნივთი", "."]]
    )
    for index in range(len(words)):
        proposed = list(words)
        proposed[index] = "სხვა"
        assert model.replacement_gain(words, index, "სხვა") == pytest.approx(
            model.score(proposed) - model.score(words)
        )
