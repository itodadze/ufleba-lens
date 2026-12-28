"""Conditional edits must remain compatible with their actual prerequisites."""

from dataclasses import replace

import pytest

from ufleba_lens.spelling.dependencies import resolve_dependencies
from ufleba_lens.spelling.grammar_rules.context import RequiredEdit
from ufleba_lens.spelling.models import (
    ClauseLink,
    CorrectionDependencyError,
    ModifierLink,
    preview_corrections,
)
from ufleba_lens.text import tokenize


def edit(issue, replacement=None):
    return (
        issue.start,
        issue.end,
        issue.original,
        replacement or issue.suggestions[0].replacement,
    )


@pytest.mark.parametrize("serialized", [False, True])
def test_adjective_preview_requires_the_corrected_noun(checker, serialized):
    result = checker.check("მოვაჭრემ კარგმა ნივთს დააბრუნა.")
    adjective, noun = result.issues
    assert adjective.dependencies[0].original == "ნივთს"
    checked = result.to_dict() if serialized else result
    with pytest.raises(CorrectionDependencyError, match="ნივთს"):
        preview_corrections(checked, [edit(adjective)])
    assert preview_corrections(checked, [edit(adjective), edit(noun)]) == (
        "მოვაჭრემ კარგი ნივთი დააბრუნა."
    )
    assert result.text == "მოვაჭრემ კარგმა ნივთს დააბრუნა."


def test_dependencies_use_the_merged_case_and_number_proposal(checker):
    result = checker.check("მოვაჭრემ სამი კარგმა ნივთებს დააბრუნა.")
    adjective, noun = result.issues
    assert adjective.dependencies[0].replacements == ("ნივთი",)
    assert preview_corrections(result, [edit(adjective), edit(noun)]) == (
        "მოვაჭრემ სამი კარგი ნივთი დააბრუნა."
    )


def test_supplied_links_share_the_final_noun_case_with_modifier_checks(checker):
    result = checker.check(
        "მოვაჭრე კარგმა ნივთს დააბრუნა.",
        clause_links=[ClauseLink(3, 0, 2)],
        modifier_links=[ModifierLink(1, 2)],
    )
    assert [(i.original, i.suggestions[0].replacement) for i in result.issues] == [
        ("მოვაჭრე", "მოვაჭრემ"),
        ("კარგმა", "კარგი"),
        ("ნივთს", "ნივთი"),
    ]
    assert preview_corrections(result, [edit(i) for i in result.issues]) == (
        "მოვაჭრემ კარგი ნივთი დააბრუნა."
    )


def test_grammar_requires_the_specific_adjective_spelling_repair(checker):
    result = checker.check("ჩვენ მივიღე სამი დაზიანებულლი ნივთები.")
    verb, spelling, noun = result.issues
    for dependent in (verb, noun):
        assert dependent.dependencies[0].replacements == ("დაზიანებული",)
        with pytest.raises(CorrectionDependencyError):
            preview_corrections(result, [edit(dependent)])
        # A different spelling proposal does not license the assumed phrase.
        with pytest.raises(CorrectionDependencyError):
            preview_corrections(result, [edit(dependent), edit(spelling, "დაზიანებულ")])
    assert preview_corrections(result, [edit(i) for i in result.issues]) == (
        "ჩვენ მივიღეთ სამი დაზიანებული ნივთი."
    )


def test_repeated_words_have_span_specific_dependencies(checker):
    result = checker.check("მოვაჭრემ კარგმა ნივთს დააბრუნა. კარგმა ნივთმა.")
    first_adjective, noun = result.issues[:2]
    assert first_adjective.dependencies[0].start == noun.start
    assert preview_corrections(result, [edit(first_adjective), edit(noun)]) == (
        "მოვაჭრემ კარგი ნივთი დააბრუნა. კარგმა ნივთმა."
    )


def test_preview_rejects_stale_and_unproposed_edits_and_deduplicates(checker):
    result = checker.check("ჩვენ მივიღე ნივთი.")
    (issue,) = result.issues
    selected = edit(issue)
    assert preview_corrections(result, [selected, selected]) == "ჩვენ მივიღეთ ნივთი."
    with pytest.raises(ValueError, match="proposed"):
        preview_corrections(result, [edit(issue, "მიიღეთ")])
    with pytest.raises(ValueError, match="stale"):
        preview_corrections(result, [(0, 6, "მივიღე", "მივიღეთ")])


def test_unavailable_prerequisite_removes_a_downstream_chain(checker):
    result = checker.check("ჩვენ მივიღე სამი დაზიანებულლი ნივთები.")
    verb, _, noun = result.issues
    conditions = {
        (verb.start, verb.end, verb.rule_id): (
            RequiredEdit(4, "Needs the noun edit.", replacement="ნივთი"),
        ),
        (noun.start, noun.end, noun.rule_id): (
            RequiredEdit(
                3, "Needs the missing spelling edit.", replacement="დაზიანებული"
            ),
        ),
    }
    diagnostics = []
    assert not resolve_dependencies(
        (verb, noun), conditions, tokenize(result.text), checker.readings, diagnostics
    )
    assert len(diagnostics) == 2
    assert {d.code for d in diagnostics} == {"dependency_unavailable"}


def test_preview_rejects_a_stale_dependency_record(checker):
    result = checker.check("მოვაჭრემ კარგმა ნივთს დააბრუნა.")
    adjective, noun = result.issues
    adjective = replace(
        adjective,
        dependencies=(replace(adjective.dependencies[0], original="stale"),),
    )
    result = replace(result, issues=(adjective, noun))
    with pytest.raises(ValueError, match="stale"):
        preview_corrections(result, [edit(adjective), edit(noun)])
