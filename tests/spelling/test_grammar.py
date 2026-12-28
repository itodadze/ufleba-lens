"""Every registered rule has a triggering example and a grammatical control."""

from itertools import permutations

import pytest

from ufleba_lens.spelling.models import ClauseLink, ModifierLink
from ufleba_lens.spelling.rules import PERSONAL_HOSTS, POSTPOSITIONS, RULES, SUBJECT_IDS


@pytest.mark.parametrize(
    "pronoun,bad,good",
    [
        ("მე", "მიიღე", "მივიღე"),
        ("შენ", "მივიღე", "მიიღე"),
        ("ჩვენ", "მივიღე", "მივიღეთ"),
        ("თქვენ", "მიიღე", "მიიღეთ"),
    ],
)
def test_explicit_pronoun_agreement(checker, pronoun, bad, good):
    issues = checker.check(f"{pronoun} {bad} ნივთი.").issues
    (issue,) = [i for i in issues if i.rule_id == "subject." + SUBJECT_IDS[pronoun]]
    assert issue.suggestions[0].replacement == good
    assert not [
        i
        for i in checker.check(f"{pronoun} {good} ნივთი.").issues
        if i.kind == "grammar"
    ]


@pytest.mark.parametrize("marker", POSTPOSITIONS)
def test_postposition_case(checker, marker):
    (issue,) = [
        i for i in checker.check(f"მოვაჭრეს {marker}.").issues if i.kind == "grammar"
    ]
    assert issue.rule_id == "postposition." + marker
    assert "მოვაჭრის" in {s.replacement for s in issue.suggestions}
    assert not [
        i for i in checker.check(f"მოვაჭრის {marker}.").issues if i.kind == "grammar"
    ]


@pytest.mark.parametrize("bad,details", PERSONAL_HOSTS.items())
def test_personal_pronoun_postposition_hosts(checker, bad, details):
    good, identifier = details
    (issue,) = [i for i in checker.check(f"{bad} მიერ.").issues if i.kind == "grammar"]
    assert issue.rule_id == "personal_postposition." + identifier
    assert issue.suggestions[0].replacement == good
    assert not [i for i in checker.check(f"{good} მიერ.").issues if i.kind == "grammar"]


@pytest.mark.parametrize(
    "bad,good,role,series",
    [
        ("მოვაჭრემ ნივთს დააბრუნებს", "მოვაჭრე", "subject", "present_future"),
        ("მოვაჭრე ნივთი დააბრუნებს", "ნივთს", "object", "present_future"),
        ("მოვაჭრე ნივთი დააბრუნა", "მოვაჭრემ", "subject", "aorist_optative"),
        ("მოვაჭრემ ნივთს დააბრუნა", "ნივთი", "object", "aorist_optative"),
    ],
)
def test_reviewed_domain_clause_case_is_automatic_and_supports_declared_links(
    checker, bad, good, role, series
):
    automatic = [
        i for i in checker.check(bad).issues if i.rule_id == f"class1.{role}.{series}"
    ]
    assert bool(automatic) == (
        (role, series) in {("subject", "present_future"), ("object", "aorist_optative")}
    )
    result = checker.check(bad, clause_links=[ClauseLink(2, 0, 1)])
    (issue,) = [i for i in result.issues if i.rule_id == f"class1.{role}.{series}"]
    assert good in {s.replacement for s in issue.suggestions}
    clean = (
        "მოვაჭრე ნივთს დააბრუნებს"
        if series == "present_future"
        else "მოვაჭრემ ნივთი დააბრუნა"
    )
    assert not [
        i
        for i in checker.check(clean, clause_links=[ClauseLink(2, 0, 1)]).issues
        if i.kind == "grammar"
    ]


@pytest.mark.parametrize(
    "bad,good,case",
    [
        ("კარგმა ნივთი", "კარგი", "nominative"),
        ("კარგი ნივთმა", "კარგმა", "ergative"),
        ("კარგმა ნივთს", "კარგ", "dative"),
        ("კარგმა ნივთის", "კარგი", "genitive"),
    ],
)
def test_supplied_modifier_link_checks_case_without_copying_number(
    checker, bad, good, case
):
    (issue,) = [
        i
        for i in checker.check(bad, modifier_links=[ModifierLink(0, 1)]).issues
        if i.kind == "grammar"
    ]
    assert issue.rule_id == "modifier." + case
    assert good in {s.replacement for s in issue.suggestions}
    assert not [
        i
        for i in checker.check(
            good + " " + bad.split()[1], modifier_links=[ModifierLink(0, 1)]
        ).issues
        if i.kind == "grammar"
    ]


@pytest.mark.parametrize("order", list(permutations(("მოვაჭრე", "ნივთი", "დააბრუნა"))))
def test_explicit_role_links_survive_free_word_order(checker, order):
    links = [
        ClauseLink(
            order.index("დააბრუნა"), order.index("მოვაჭრე"), order.index("ნივთი")
        )
    ]
    (issue,) = [
        i
        for i in checker.check(" ".join(order), clause_links=links).issues
        if i.kind == "grammar"
    ]
    assert (
        issue.original == "მოვაჭრე" and issue.suggestions[0].replacement == "მოვაჭრემ"
    )


@pytest.mark.parametrize(
    "text",
    [
        "ნივთები დაბრუნდება.",
        "ჩვენ თქვენ გამოგიგზავნით ნივთს.",
        "ჩვენ გამოგვიგზავნოთ ნივთი.",
        "„ჩვენ მივიღე ნივთი“",
        "ჩვენ მივიღეთ ნივთი, მე მივიღე თანხა.",
    ],
)
def test_ambiguity_coordination_quotes_and_inanimate_plurals_do_not_trigger(
    checker, text
):
    assert not [i for i in checker.check(text).issues if i.kind == "grammar"]


def test_invalid_links_rejected_and_catalog_has_unique_checks(checker):
    assert len(RULES) == len({rule.id for rule in RULES}) == 28
    with pytest.raises(ValueError):
        checker.check("ნივთი", clause_links=[ClauseLink(4, 0)])
    with pytest.raises(ValueError):
        checker.check("ნივთი", modifier_links=[ModifierLink(0, 0)])
