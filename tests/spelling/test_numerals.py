"""Number corrections preserve case and stop at uncertain phrase boundaries."""

from dataclasses import replace

import pytest

from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.spelling.models import apply_edits
from ufleba_lens.spelling.numerals import counted_nouns
from ufleba_lens.text import tokenize


def numeral_issues(checker, text):
    return [i for i in checker.check(text).issues if i.rule_id == "numeral.noun_number"]


@pytest.mark.parametrize(
    "count,bad,good",
    [
        ("სამი", "ნივთები", "ნივთი"),
        ("სამ", "ნივთებს", "ნივთს"),
        ("სამი", "ნივთების", "ნივთის"),
        ("სამი", "ნივთებით", "ნივთით"),
        ("სამ", "ნივთებად", "ნივთად"),
        ("სამმა", "ნივთებმა", "ნივთმა"),
        ("ორმა", "მომხმარებლებმა", "მომხმარებელმა"),
        ("ორი", "ხელშეკრულებები", "ხელშეკრულება"),
        ("რვა", "ფოტოები", "ფოტო"),
        ("ერთი", "ნივთები", "ნივთი"),
        ("ოცდახუთი", "ნივთები", "ნივთი"),
        ("ორმოცდარვა", "ნივთები", "ნივთი"),
        ("ოცდახუთ", "ნივთებს", "ნივთს"),
        ("ას ოცდახუთი", "ნივთები", "ნივთი"),
        ("3", "ნივთები", "ნივთი"),
        ("25", "ნივთების", "ნივთის"),
    ],
)
def test_cardinal_counts_generate_singular_in_the_same_case(checker, count, bad, good):
    text = f"{count} {bad}."
    (issue,) = numeral_issues(checker, text)
    assert issue.original == bad
    assert issue.suggestions[0].replacement == good
    assert text[issue.start : issue.end] == bad
    assert not numeral_issues(checker, f"{count} {good}.")


@pytest.mark.parametrize(
    "text,bad,good",
    [
        ("სამი დაზიანებული ნივთები", "ნივთები", "ნივთი"),
        ("სამ დაზიანებულ ნივთებს", "ნივთებს", "ნივთს"),
        ("სამი დაზიანებული ნივთების", "ნივთების", "ნივთის"),
        ("სამმა დაზიანებულმა ნივთებმა", "ნივთებმა", "ნივთმა"),
        ("სამი კარგი დაზიანებული ნივთები", "ნივთები", "ნივთი"),
        ("სამი ნივთები და ორი ფოტოები", "ნივთები", "ნივთი"),
    ],
)
def test_adjectives_and_separate_coordinated_phrases(checker, text, bad, good):
    issues = numeral_issues(checker, text)
    issue = next(i for i in issues if i.original == bad)
    assert issue.suggestions[0].replacement == good
    if "და" in text.split():
        assert len(issues) == 2


def test_original_example_has_three_independent_reviewable_edits(checker):
    text = "ჩვენ მივიღე სამი დაზიანებულლი ნივთები."
    result = checker.check(text)
    assert result.text == text
    assert [(i.original, i.suggestions[0].replacement) for i in result.issues] == [
        ("მივიღე", "მივიღეთ"),
        ("დაზიანებულლი", "დაზიანებული"),
        ("ნივთები", "ნივთი"),
    ]
    assert "დაზიანებულლი → დაზიანებული" in result.issues[-1].message
    assert (
        apply_edits(
            text,
            [
                (i.start, i.end, i.original, i.suggestions[0].replacement)
                for i in result.issues
            ],
        )
        == "ჩვენ მივიღეთ სამი დაზიანებული ნივთი."
    )
    assert not checker.check("ჩვენ მივიღეთ სამი დაზიანებული ნივთი.").issues


@pytest.mark.parametrize(
    "text",
    [
        "დაზიანებული ნივთები",  # Ordinary plural without a counting numeral.
        "მესამე ნივთები",  # Ordinal, not a counting numeral.
        "სამ-სამი ნივთები",  # Distributive: deliberately outside this rule.
        "3.5 ნივთები",
        "3% ნივთები",
        "3-5 ნივთები",
        "მე-3 ნივთები",
        "№ 3 ნივთები",
        "# 3 ნივთები",
        "003 ნივთები",
        "0 ნივთები",
        "სამი, ნივთები",
        "სამი და ნივთები",
        "სამი მივიღე ნივთები",
        "სამი ნივთის მომხმარებლები",  # Stop at the singular genitive noun.
        "სამი ჰჰჰჰჰჰჰჰჰ ნივთები",  # Never skip arbitrary unknown tokens.
        "სამი ნვთი ნივთები",  # A noun spelling repair cannot bridge a modifier.
        "სამი მივღე ნივთები",  # Nor can a repaired finite verb.
        "სამი კარგად ნივთები",  # An adverb is not an attributive adjective.
        "სამი კარგი კარგი კარგი ნივთები",  # Bounded phrase, not arbitrary search.
        "სამი ნივთებშიც",
        "სამი ნივთებია",
        "სამი ნივთებიც",
        "სამის ნივთები",  # Independent genitive numeral, not attributive სამი.
        "სამით ნივთები",
        "სამმა ნივთები",  # Incompatible numeral–noun case.
        "„სამი ნივთები“",
        '"სამი ნივთები"',
        "(სამი ნივთები)",
    ],
)
def test_does_not_guess_across_boundaries_or_unsupported_constructions(checker, text):
    assert not numeral_issues(checker, text)


def test_quotes_close_without_disabling_later_unquoted_phrases(checker):
    (issue,) = numeral_issues(checker, "„სამი ნივთები“; სამი ნივთები.")
    assert issue.start == len("„სამი ნივთები“; სამი ")


def test_number_or_lemma_ambiguity_blocks_the_rule():
    tokens = tokenize("სამი ნივთები")
    plural = MorphAnalysis.create(
        "ნივთი", "noun", {"number": "plural", "case": "nominative"}
    )
    alternatives = [
        MorphAnalysis.create("ნივთები", "noun"),
        MorphAnalysis.create(
            "ნივთი", "noun", {"number": "singular", "case": "nominative"}
        ),
        replace(plural, lemma="სხვა"),
    ]
    for other in alternatives:
        assert not list(counted_nouns(tokens, [[], [plural, other]], {}))


@pytest.mark.parametrize("text", ["სამმა ნივთმა", "ოცდახუთმა ნივთმა", "რვა ფოტო"])
def test_supported_count_forms_are_not_flagged_as_misspellings(checker, text):
    assert not checker.check(text).issues
