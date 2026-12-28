"""Case corrections need grammatical anchors, independent of a noun's identity."""

from dataclasses import replace
from itertools import permutations

import pytest

from ufleba_lens.spelling.grammar_rules.context import RuleContext
from ufleba_lens.spelling.models import ClauseLink, apply_edits
from ufleba_lens.spelling.syntax_links import infer_clause_links
from ufleba_lens.text import tokenize


@pytest.mark.parametrize(
    "text,corrected",
    [
        ("მე ნივთმა შევიძინე.", "მე ნივთი შევიძინე."),
        ("მე ხუთი ნივთებმა შევიძინე.", "მე ხუთი ნივთი შევიძინე."),
        ("მე ექიმმა მივიღე.", "მე ექიმი მივიღე."),
        ("მე ქვამ შევიძინე.", "მე ქვა შევიძინე."),
        ("თქვენ სტუდენტმა მიიღეთ.", "თქვენ სტუდენტი მიიღეთ."),
        ("ჩვენ წერილმა დავწერეთ.", "ჩვენ წერილი დავწერეთ."),
        ("მე ექიმი მივიღებ.", "მე ექიმს მივიღებ."),
    ],
)
def test_explicit_subject_licenses_generic_object_case_corrections(
    checker, text, corrected
):
    result = checker.check(text)
    grammar = [i for i in result.issues if i.kind == "grammar"]
    assert len(grammar) == 1
    issue = grammar[0]
    assert issue.rule_id.startswith("class1.object.")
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
    assert not [i for i in checker.check(corrected).issues if i.kind == "grammar"]


@pytest.mark.parametrize(
    "text",
    [
        "ნივთმა შევიძინე.",
        "მყიდველმა შევიძინე.",
        "მოვაჭრე ნივთი დააბრუნა.",
        "ექიმი სტუდენტი მიიღო.",
        "მოვაჭრეებმა ნივთი დააბრუნა.",
        "რატომ არ მოიტანეთ ჩემი პროდუქტმა?",
        "გუშინ ხუთი ნივთმა შევიძინე და ჯერ არ მოსულა.",
        "მოვაჭრემ ნივთმა შევიძინე.",
        "მე თქვენ ნივთმა მოიტანეთ.",
        "ნივთებში ვიყიდე.",
        "ნივთებიც ვიყიდე.",
        "„მე ნივთმა შევიძინე“.",
    ],
)
def test_unanchored_or_ambiguous_constructions_abstain(checker, text):
    assert not [i for i in checker.check(text).issues if i.kind == "grammar"]


@pytest.mark.parametrize("order", list(permutations(("ექიმმა", "სტუდენტს", "მიიღო"))))
def test_case_evidence_identifies_roles_for_unlisted_nouns_in_any_order(checker, order):
    (issue,) = [i for i in checker.check(" ".join(order)).issues if i.kind == "grammar"]
    assert (
        issue.original == "სტუდენტს" and issue.suggestions[0].replacement == "სტუდენტი"
    )


def test_supplied_roles_override_automatic_inference(checker):
    result = checker.check(
        "ნივთმა შევიძინე", clause_links=[ClauseLink(1, direct_object=0)]
    )
    (issue,) = [i for i in result.issues if i.kind == "grammar"]
    assert issue.rule_id == "class1.object.aorist_optative"


def test_a_shared_lemma_does_not_make_an_unreviewed_voice_a_transitive_frame(checker):
    tokens = tokenize("მე ნივთმა შევიძინე")
    readings = [checker.readings(t.form) for t in tokens]
    context = RuleContext(checker.morphology, tokens, readings)
    values = context.verb_readings("შევიძინე")
    context.verb_readings = lambda word: tuple(
        replace(a, source_citation="შეეძინება") for a in values
    )
    assert not list(infer_clause_links(context))


def test_dative_recipient_is_not_relabelled_as_direct_object(checker):
    assert not [
        i
        for i in checker.check("მოვაჭრემ მომხმარებელს მიაწოდა").issues
        if i.kind == "grammar"
    ]


def test_case_constraints_can_disambiguate_person_readings_without_word_lists(checker):
    tokens = tokenize("ექიმმა სტუდენტს მიიღო")
    ctx = RuleContext(
        checker.morphology, tokens, [checker.readings(t.form) for t in tokens]
    )
    readings = ctx.verb_readings("მიიღო")
    alternate = replace(
        readings[0],
        features=replace(readings[0].features, person=2, screeve="optative"),
    )
    ctx.verb_readings = lambda word: (*readings, alternate)
    (link,) = infer_clause_links(ctx)
    assert (link.subject, link.direct_object) == (0, 1)


def test_subject_and_object_features_from_different_readings_are_not_combined(checker):
    tokens = tokenize("ექიმმა სტუდენტს მიიღო")
    ctx = RuleContext(
        checker.morphology, tokens, [checker.readings(t.form) for t in tokens]
    )
    base = ctx.verb_readings("მიიღო")[0]
    first = replace(
        base,
        features=replace(
            base.features, person=3, object_person=1, object_role="direct_object"
        ),
    )
    second = replace(
        base,
        features=replace(
            base.features, person=2, object_person=3, object_role="direct_object"
        ),
    )
    ctx.verb_readings = lambda word: (first, second)
    assert not tuple(infer_clause_links(ctx))
