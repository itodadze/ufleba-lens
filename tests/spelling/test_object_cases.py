"""Clear goods-object errors work automatically; ambiguous clauses stay untouched."""

from dataclasses import replace

import pytest

from ufleba_lens.spelling.models import ClauseLink, apply_edits
from ufleba_lens.spelling.object_cases import infer_object_links
from ufleba_lens.text import tokenize


@pytest.mark.parametrize(
    "text,corrected",
    [
        (
            "გუშინ ხუთი ნივთმა შევიძინე და ჯერ არ მოსულა.",
            "გუშინ ხუთი ნივთი შევიძინე და ჯერ არ მოსულა.",
        ),
        ("რატომ არ მოიტანეთ ჩემი პროდუქტმა?", "რატომ არ მოიტანეთ ჩემი პროდუქტი?"),
        ("ნივთმა შევიძინე.", "ნივთი შევიძინე."),
        ("შევიძინე ნივთმა.", "შევიძინე ნივთი."),
        ("რატომ ჩემი პროდუქტმა არ მოიტანეთ?", "რატომ ჩემი პროდუქტი არ მოიტანეთ?"),
        ("რატომ არ მოიტანეთ ჩემი პროდუქტებმა?", "რატომ არ მოიტანეთ ჩემი პროდუქტები?"),
        ("გუშინ ნივთს შევიძინე.", "გუშინ ნივთი შევიძინე."),
        ("ხუთი ნივთებმა შევიძინე.", "ხუთი ნივთი შევიძინე."),
        ("სამი პროდუქტებს მოვიტანე.", "სამი პროდუქტი მოვიტანე."),
        ("შენ ამანათმა მოიტანე.", "შენ ამანათი მოიტანე."),
        ("წიგნმა ვიყიდე.", "წიგნი ვიყიდე."),
        ("იყიდე წიგნმა.", "იყიდე წიგნი."),
        ("მიიტანეთ ამანათმა.", "მიიტანეთ ამანათი."),
        ("ამანათმა მოვიტანო?", "ამანათი მოვიტანო?"),
    ],
)
def test_automatic_object_case_in_known_purchase_and_delivery_clauses(
    checker, text, corrected
):
    result = checker.check(text)
    assert result.text == text
    (issue,) = result.issues
    assert issue.rule_id == "goods_object.aorist_optative"
    assert (
        apply_edits(
            text,
            [
                (
                    issue.start,
                    issue.end,
                    issue.original,
                    issue.suggestions[0].replacement,
                )
            ],
        )
        == corrected
    )
    assert not checker.check(corrected).issues
    if issue.original in {"ნივთებმა", "პროდუქტებს"}:
        assert "numeral.noun_number" in issue.related_rules


@pytest.mark.parametrize(
    "text",
    [
        "ნივთები ვიყიდე.",
        "ხუთი ნივთი შევიძინე.",
        "რატომ არ მოიტანეთ ჩემი პროდუქტი?",
        "მოვაჭრემ ნივთი იყიდა.",  # Human actor, third-person subject.
        "მყიდველმა შევიძინე.",  # Human noun may be a mistyped subject.
        "მოვაჭრემ ნივთმა შევიძინე.",  # Multiple possible nominal heads.
        "ნივთმა პროდუქტმა შევიძინე.",
        "მე თქვენ ნივთმა მოიტანეთ.",  # Competing pronouns.
        "ნივთებში ვიყიდე.",  # Bound postposition cannot disappear.
        "ნივთიც ვიყიდე.",  # Clitic cannot disappear.
        "ნივთის შესახებ ვიყიდე.",  # This noun belongs to a postpositional phrase.
        "ნივთმა მივიღე.",  # Unreviewed verb frame: use explicit links.
        "ნივთმა მოიტანს.",  # Third-person subject is not inferred.
        "ნივთმა მოიტანთ.",  # Series I: this automatic rule only handles II.
        "ნივთმა მიმიღია.",  # Inversion is outside this rule.
        "ნივთმა მოვიტანე მოიტანეთ.",  # Two predicates in one scope.
        "ნივთმა ჰჰჰჰჰჰ მოვიტანე.",  # Unknown material: do not infer a role.
        "„ნივთმა შევიძინე.“",
    ],
)
def test_does_not_generalize_to_ambiguous_roles_other_frames_or_quoted_text(
    checker, text
):
    assert not [
        i
        for i in checker.check(text).issues
        if i.rule_id == "goods_object.aorist_optative"
    ]


def test_explicit_links_take_precedence_over_automatic_role_inference(checker):
    result = checker.check(
        "ნივთმა შევიძინე",
        clause_links=(link for link in [ClauseLink(1, direct_object=0)]),
    )
    (issue,) = [i for i in result.issues if i.kind == "grammar"]
    assert issue.rule_id == "class1.object.aorist_optative"


def test_scope_stops_at_coordination_and_does_not_rewrite_the_second_clause(checker):
    result = checker.check("ნივთმა მოვიტანე და პროდუქტმა მოიტანს.")
    (issue,) = [i for i in result.issues if i.kind == "grammar"]
    assert issue.original == "ნივთმა"


def test_a_shared_lemma_does_not_make_a_different_voice_a_transitive_frame(checker):
    tokens = tokenize("ნივთმა შევიძინე")
    readings = [checker.readings(t.form) for t in tokens]
    values = checker.morphology.verbs.analyze("შევიძინე")
    assert values
    other_voice = [replace(a, source_citation="შეეძინება") for a in values]
    assert not list(infer_object_links(tokens, readings, lambda word: other_voice))
