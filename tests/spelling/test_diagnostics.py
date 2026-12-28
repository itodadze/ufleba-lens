"""Abstention is observable without being counted as a detected error."""

import pytest


@pytest.mark.parametrize(
    "text,code",
    [
        ("ექიმი სტუდენტი მიიღო.", "ambiguous_roles"),
        ("მოვაჭრეებმა ნივთი დააბრუნა.", "missing_animacy"),
        ("მე და შენ მივიღეთ ნივთი.", "coordination"),
        ("ნივთმა შევიძინე.", "unanchored_argument"),
        ("წერილი მიუხედავად ექიმის.", "ambiguous_attachment"),
    ],
)
def test_abstention_explains_why_without_inventing_an_error(checker, text, code):
    result = checker.check(text)
    assert not result.issues
    assert code in {d.code for d in result.diagnostics}
    assert result.to_dict()["coverage"] == "limited"
    assert result.to_dict()["issues"] == []
    assert all(0 <= d.start < d.end <= len(text) for d in result.diagnostics)
    assert len(result.diagnostics) == len(set(result.diagnostics))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ჩვენ მივიღე ნივთი და თქვენ მიიღე წიგნი.", ["მივიღეთ", "მიიღეთ"]),
        ("ჩვენ მივიღე ნივთი. მე და შენ მივიღეთ წიგნი.", ["მივიღეთ"]),
    ],
)
def test_coordination_in_another_clause_does_not_disable_supported_checks(
    checker, text, expected
):
    result = checker.check(text)
    assert [i.suggestions[0].replacement for i in result.issues] == expected


def test_no_diagnostics_does_not_claim_complete_grammar_coverage(checker):
    result = checker.check("მოვაჭრემ ნივთი დააბრუნა.")
    assert not result.issues and not result.diagnostics
    assert result.to_dict()["coverage"] == "supported_checks_only"
