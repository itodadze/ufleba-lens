"""Real project lexicon checks with independent expected Georgian forms."""

import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.morphology.verbs.fst import (
    VerbAnalysis,
    VerbFeatures,
    VerbForm,
    VerbFST,
)
from ufleba_lens.morphology.verbs.lexicon import _read_rules

REVIEWS = PROJECT_ROOT / "data/fst/verbs"


@pytest.fixture(scope="module")
def reviewed():
    forms = [
        VerbForm(
            row["form"],
            VerbAnalysis(
                row["lemma"],
                "verbal_noun",
                row["source_citation"],
                VerbFeatures(**row["features"]),
                "reviewed",
            ),
        )
        for row in json.loads((REVIEWS / "forms.json").read_text())
    ]
    return VerbFST(forms, _read_rules(REVIEWS / "rules.csv"))


@pytest.mark.parametrize(
    "lemma,screeve,person,number,word",
    [
        ("გაგზავნა", "future", 1, "singular", "გავგზავნი"),
        ("გაგზავნა", "future", 3, "plural", "გაგზავნიან"),
        ("მიღება", "aorist", 1, "singular", "მივიღე"),
        ("მიღება", "aorist", 3, "singular", "მიიღო"),
        ("გადახდა", "future", 1, "singular", "გადავიხდი"),
        ("გადახდა", "aorist", 3, "plural", "გადაიხადეს"),
        ("შესწავლა", "optative", 1, "plural", "შევისწავლოთ"),
        ("შეზღუდვა", "present", 3, "singular", "ზღუდავს"),
        ("განთავსება", "future", 1, "singular", "განვათავსებ"),
        ("აღმოჩენა", "aorist", 1, "singular", "აღმოვაჩინე"),
        ("შესწორება", "aorist", 1, "plural", "შევასწორეთ"),
        ("მითითება", "aorist", 2, "plural", "მიუთითეთ"),
        ("გასაჩივრება", "optative", 3, "singular", "გასაჩივრდეს"),
        ("მიწოდება", "optative", 3, "singular", "მიაწოდოს"),
        ("განსაზღვრა", "optative", 1, "singular", "განვუსაზღვრო"),
        ("განსაზღვრა", "optative", 3, "singular", "განუსაზღვროს"),
        ("დაბრუნება", "future", 1, "plural", "დაგიბრუნებთ"),
        ("ცხადყოფა", "present", 3, "singular", "ცხადყოფს"),
        ("შეტყობინება", "future", 1, "plural", "შეგატყობინებთ"),
        ("დაბრუნება", "aorist", 2, "plural", "დამიბრუნეთ"),
        ("შეთანხმება", "future", 3, "plural", "შეთანხმდებიან"),
        ("გაანალიზება", "optative", 3, "singular", "გააანალიზოს"),
    ],
)
def test_domain_analysis_and_generation(reviewed, lemma, screeve, person, number, word):
    assert word in reviewed.generate(
        lemma, screeve=screeve, person=person, number=number
    )
    assert any(
        a.lemma == lemma
        and (a.features.screeve, a.features.person, a.features.number)
        == (screeve, person, number)
        for a in reviewed.analyze(word)
    )


def test_please_number_is_resolved_by_context_not_frozen_for_all_sentences(reviewed):
    readings = reviewed.analyze("გთხოვთ")
    assert {(a.features.number, a.features.object_number) for a in readings} == {
        ("singular", "plural"),
        ("plural", "singular"),
        ("plural", "plural"),
    }


def test_irregular_subject_and_recipient_are_not_conflated(reviewed):
    (reading,) = reviewed.analyze("ჩამომეჭრა")
    assert reading.features.person == 3
    assert reading.features.object_person == 1
    assert reading.features.inverted is False
    (ability,) = reviewed.analyze("შემიძლია")
    assert ability.features.person == 1
    assert ability.features.inverted is True
