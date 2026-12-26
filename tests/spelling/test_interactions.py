"""Regression checks for interacting rules, quotations, attached forms and offsets."""

import pytest

from ufleba_lens.spelling.models import ClauseLink, apply_edits
from ufleba_lens.spelling.rules import POSTPOSITIONS


@pytest.mark.parametrize("marker", POSTPOSITIONS)
@pytest.mark.parametrize("head", ["ნივთები", "ნივთებს", "ნივთების"])
def test_number_and_case_constraints_produce_one_compatible_edit(checker, marker, head):
    text = f"სამი {head} {marker}."
    result = checker.check(text)
    (issue,) = [i for i in result.issues if i.kind == "grammar"]
    assert issue.original == head
    assert issue.suggestions[0].replacement == "ნივთის"
    if head != "ნივთების":
        assert issue.related_rules == ("postposition." + marker,)
    assert not [
        i for i in checker.check(f"სამი ნივთის {marker}.").issues if i.kind == "grammar"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "„მოვაჭრეს მიერ“",
        '"მოვაჭრეს მიერ"',
        "„ნივთი. მოვაჭრეს მიერ“",
        "„ნივთი. ჩვენ მივიღე ნივთი.“",
        "«ჩვენ მივიღე ნივთი.»",
        "(ჩვენ მივიღე ნივთი.)",
        "[ჩვენ მივიღე ნივთი.]",
        "„ჩვენ მივიღე ნივთი.",  # Unclosed quotation: abstain conservatively.
    ],
)
def test_automatic_grammar_stays_out_of_quoted_content_across_periods(checker, text):
    assert not [i for i in checker.check(text).issues if i.kind == "grammar"]


def test_checks_resume_after_a_closed_quotation(checker):
    text = "„მოვაჭრეს მიერ“. მოვაჭრეს მიერ."
    (issue,) = [i for i in checker.check(text).issues if i.kind == "grammar"]
    assert issue.start == text.rindex("მოვაჭრეს")


@pytest.mark.parametrize("host", ["ნივთებიც", "ნივთებსაც", "ნივთებში", "ნივთებია"])
def test_case_proposals_do_not_strip_clitics_postpositions_or_copulas(checker, host):
    assert not [
        i for i in checker.check(host + " შესახებ").issues if i.kind == "grammar"
    ]


def test_supplied_roles_cannot_silently_discard_an_attached_clitic(checker):
    text = "მოვაჭრეც ნივთი დააბრუნა"
    assert not [
        i
        for i in checker.check(text, clause_links=[ClauseLink(2, 0, 1)]).issues
        if i.kind == "grammar"
    ]


def test_conflicting_explicit_case_links_are_explained(checker):
    with pytest.raises(ValueError, match="Conflicting grammar constraints"):
        checker.check(
            "მოვაჭრეს ნივთი დააბრუნა დააბრუნებს",
            clause_links=[ClauseLink(2, 0, 1), ClauseLink(3, 0, 1)],
        )


@pytest.mark.parametrize("uppercase", [False, True])
def test_combined_edits_preserve_unicode_case_whitespace_and_line_breaks(
    checker, uppercase
):
    source = "ჩვენ  მივიღე\nსამი დაზიანებულლი ნივთები."
    expected = "ჩვენ  მივიღეთ\nსამი დაზიანებული ნივთი."
    if uppercase:
        source, expected = source.upper(), expected.upper()
    result = checker.check(source)
    assert len(result.issues) == 3
    assert (
        apply_edits(
            source,
            [
                (i.start, i.end, i.original, i.suggestions[0].replacement)
                for i in result.issues
            ],
        )
        == expected
    )
    assert result.text == source
