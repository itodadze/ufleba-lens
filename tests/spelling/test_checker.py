"""End-to-end typo suggestions, safe edits and source-text preservation."""

import pytest

from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.spelling.language_model import NgramModel
from ufleba_lens.spelling.models import apply_edits


def test_unknown_typo_gets_a_morphologically_supported_suggestion(checker):
    text = "მივიღე დაზიანებულლი ნივთი."
    result = checker.check(text)
    (issue,) = [i for i in result.issues if i.kind == "spelling"]
    assert issue.original == "დაზიანებულლი"
    assert issue.suggestions[0].replacement == "დაზიანებული"
    assert issue.suggestions[0].distance == 1
    assert text[issue.start : issue.end] == issue.original
    assert result.text == text


def test_selected_edits_preserve_whitespace_and_reject_stale_or_overlapping_spans():
    text = "ჩვენ  მივიღე\nნივთი."
    assert apply_edits(text, [(6, 12, "მივიღე", "მივიღეთ")]) == "ჩვენ  მივიღეთ\nნივთი."
    with pytest.raises(ValueError):
        apply_edits(text, [(6, 12, "სხვა", "მივიღეთ")])
    with pytest.raises(ValueError):
        apply_edits("აბგ", [(0, 2, "აბ", "ა"), (1, 3, "ბგ", "ბ")])


def test_empty_text_foreign_names_numbers_and_unknowns_are_not_silently_rewritten(
    checker,
):
    assert checker.check("").issues == ()
    assert checker.check("PayPal 40.3%-ით").issues == ()
    result = checker.check("ჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰჰ")
    assert result.issues[0].kind == "unknown"
    assert result.issues[0].suggestions == ()


def test_uppercase_georgian_uses_normalized_lookup_and_preserves_case(checker):
    (issue,) = [
        i for i in checker.check("დაზიანებულლი".upper()).issues if i.kind == "spelling"
    ]
    assert issue.suggestions[0].replacement == "დაზიანებული".upper()


def test_invalid_input_is_rejected(checker):
    with pytest.raises(TypeError):
        checker.check(None)
    with pytest.raises(ValueError):
        checker.check("ა" * 10001)


def test_tiny_lm_cannot_displace_a_closer_spelling_repair(checker):
    model = NgramModel([["ხელშეკრულების", "ძალაშია"]] * 100)
    biased = SpellChecker(checker.morphology, checker.index, model)
    (issue,) = [
        i
        for i in biased.check("ხელშეკრულებბა ძალაშია").issues
        if i.kind == "spelling" and i.original == "ხელშეკრულებბა"
    ]
    assert issue.suggestions[0].replacement == "ხელშეკრულება"
    assert issue.suggestions[0].distance == 1


def test_productive_adverbs_are_recognized_and_available_as_candidates(checker):
    assert not checker.check("კარგად").issues
    (issue,) = [i for i in checker.check("კარგადდ").issues if i.kind == "spelling"]
    assert issue.suggestions[0].replacement == "კარგად"
