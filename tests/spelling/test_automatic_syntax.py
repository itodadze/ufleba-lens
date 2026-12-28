"""Automatic syntax is useful across order changes and abstains on ambiguity."""

from itertools import permutations

import pytest

from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.spelling.catalog import rule_catalog
from ufleba_lens.spelling.grammar_rules.context import RuleContext
from ufleba_lens.spelling.rules import RULES
from ufleba_lens.spelling.syntax_links import infer_clause_links
from ufleba_lens.text import tokenize


@pytest.mark.parametrize("order", list(permutations(("მოვაჭრემ", "ნივთს", "დააბრუნა"))))
def test_case_anchor_survives_all_phrase_orders(checker, order):
    issues = [i for i in checker.check(" ".join(order)).issues if i.kind == "grammar"]
    assert len(issues) == 1
    assert issues[0].original == "ნივთს"
    assert issues[0].suggestions[0].replacement == "ნივთი"


@pytest.mark.parametrize(
    "bad,good",
    [
        ("კარგმა ნივთი", "კარგი"),
        ("კარგმა ნივთს", "კარგ"),
        ("კარგი ნივთმა", "კარგმა"),
        ("კარგმა ნივთის", "კარგი"),
    ],
)
def test_local_modifier_case_is_automatic(checker, bad, good):
    (issue,) = [i for i in checker.check(bad).issues if i.kind == "grammar"]
    assert issue.rule_id.startswith("modifier.")
    assert good in {s.replacement for s in issue.suggestions}


@pytest.mark.parametrize(
    "text",
    [
        "კარგი ნივთი",
        "კარგი ნივთები",
        "კარგ ნივთს",
        "კარგმა ნივთმა",
        "მოვაჭრემ ნივთი დააბრუნა",
        "მოვაჭრე ნივთს დააბრუნებს",
        "მოვაჭრეებმა ნივთი დააბრუნეს",
        "მოვაჭრემ ნივთები დააბრუნა",
        "ნივთები დაბრუნდება",
        "„კარგმა ნივთი“",
        "მოვაჭრე მყიდველმა ნივთი დააბრუნა",
        "მოვაჭრე ნივთი უცნობიზმნა",
        "მოვაჭრის მიერ ნივთი დააბრუნა",
    ],
)
def test_correct_or_unsafe_constructions_do_not_get_new_corrections(checker, text):
    assert not [i for i in checker.check(text).issues if i.kind == "grammar"]


def test_missing_animacy_does_not_become_a_noun_identity_guess(checker):
    assert not [
        i
        for i in checker.check("მოვაჭრეებმა ნივთი დააბრუნა").issues
        if i.kind == "grammar"
    ]


def test_modifier_uses_proposed_object_case_not_the_erroneous_head_case(checker):
    issues = [
        i
        for i in checker.check("მე კარგი ნივთმა შევიძინე").issues
        if i.kind == "grammar"
    ]
    assert [(i.original, i.suggestions[0].replacement) for i in issues] == [
        ("ნივთმა", "ნივთი")
    ]


def test_rule_catalog_covers_registry_with_names_and_examples():
    rows = rule_catalog()
    assert {r["ID"] for r in rows} == {r.id for r in RULES}
    assert all(all(row.values()) and row["Incorrect"] != row["Correct"] for row in rows)


def test_case_number_and_modifier_constraints_produce_compatible_edits(checker):
    result = checker.check("მოვაჭრემ სამი კარგმა ნივთებს დააბრუნა")
    edits = {
        i.original: i.suggestions[0].replacement
        for i in result.issues
        if i.kind == "grammar"
    }
    assert edits == {"კარგმა": "კარგი", "ნივთებს": "ნივთი"}


def test_coordination_does_not_create_a_false_single_subject(checker):
    assert not [
        i
        for i in checker.check("მოვაჭრე და მყიდველმა ნივთი დააბრუნა").issues
        if i.rule_id.startswith("class1.") or i.rule_id == "subject.animate_plural"
    ]


def test_competing_noun_adjective_reading_does_not_become_a_guessed_actor(checker):
    tokens = tokenize("მოვაჭრე ნივთი დააბრუნა")
    readings = [checker.readings(t.form) for t in tokens]
    readings[0] = (
        *readings[0],
        MorphAnalysis.create("მოვაჭრე", "adjective", {"case": "nominative"}),
    )
    links = tuple(infer_clause_links(RuleContext(checker.morphology, tokens, readings)))
    assert not links
