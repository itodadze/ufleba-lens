"""Independent conjugation checks, bidirectionality and evidence precedence."""

from dataclasses import replace

import pytest

from ufleba_lens.morphology.verbs.fst import (
    CELLS,
    PATTERNS,
    VerbAnalysis,
    VerbFeatures,
    VerbForm,
    VerbFST,
    VerbRule,
    fit_rules,
    rule_forms,
)


@pytest.fixture
def receive():
    return VerbRule("მიღება", "მიიღებს", "aorist", "მი", "იღ", "v_e_o_es")


def test_receive_aorist_six_cells_round_trip(receive):
    fst = VerbFST(rules=[receive])
    expected = ("მივიღე", "მიიღე", "მიიღო", "მივიღეთ", "მიიღეთ", "მიიღეს")
    for (person, number), word in zip(CELLS, expected, strict=True):
        assert fst.generate(
            "მიღება", screeve="aorist", person=person, number=number
        ) == (word,)
        assert any(
            a.features == VerbFeatures("aorist", person, number)
            for a in fst.analyze(word)
        )
    assert fst.analyze("მივიღეე") == ()
    assert fst.generate("უცნობი", screeve="aorist", person=1, number="singular") == ()


@pytest.mark.parametrize("pattern", PATTERNS)
def test_shared_ending_states_do_not_leak_between_patterns(pattern):
    # The FST implementation and independently materialized rule forms must agree,
    # even when two different paradigms share a lemma and preverb.
    rules = [
        VerbRule("გაგზავნა", "გაგზავნის", "future", "გა", "გზავნი", "v_s_an"),
        VerbRule("წერა", "წერს", "present", "", "წერ", pattern),
    ]
    fst = VerbFST(rules=rules)
    for rule in rules:
        for item in rule_forms(rule):
            assert item.analysis in fst.analyze(item.form)
            assert item.form in fst.generate(
                rule.lemma,
                screeve=rule.screeve,
                person=item.analysis.features.person,
                number=item.analysis.features.number,
            )


def test_polypersonal_th_retains_three_plural_agreement_readings():
    rule = VerbRule(
        "გამოგზავნა",
        "გამოგიგზავნის",
        "future",
        "გამო",
        "გიგზავნ",
        "first_to_second_i",
        object_person=2,
        object_role="indirect_object",
    )
    fst = VerbFST(rules=[rule])
    readings = fst.analyze("გამოგიგზავნით")
    assert {(a.features.number, a.features.object_number) for a in readings} == {
        ("singular", "plural"),
        ("plural", "singular"),
        ("plural", "plural"),
    }
    assert all(
        a.features.person == 1 and a.features.object_person == 2 for a in readings
    )
    assert len(fst.analyze("გამოგიგზავნით", number="singular")) == 1
    assert fst.generate(
        "გამოგზავნა",
        screeve="future",
        person=1,
        number="singular",
        object_number="singular",
    ) == ("გამოგიგზავნი",)


def test_recipient_plural_does_not_make_subject_first_person():
    fst = VerbFST(
        rules=[
            VerbRule(
                "გამოგზავნა",
                "გამოგვიგზავნის",
                "optative",
                "გამო",
                "გვიგზავნ",
                "to_first_o",
                object_person=1,
                object_number="plural",
                object_role="indirect_object",
            )
        ]
    )
    (a,) = fst.analyze("გამოგვიგზავნოთ")
    assert (a.features.person, a.features.number) == (2, "plural")
    assert (a.features.object_person, a.features.object_number) == (1, "plural")


def test_reviewed_generation_beats_mistagged_form_of_without_deleting_evidence(receive):
    wrong = VerbForm(
        "აიღო",
        VerbAnalysis(
            "მიღება",
            "verbal_noun",
            "მიიღებს",
            VerbFeatures("aorist", 1, "singular"),
            "source_form_of",
        ),
    )
    fst = VerbFST([wrong], [replace(receive, evidence="reviewed")])
    assert fst.generate("მიღება", screeve="aorist", person=1, number="singular") == (
        "მივიღე",
    )
    assert set(
        fst.generate(
            "მიღება",
            screeve="aorist",
            person=1,
            number="singular",
            include_source_variants=True,
        )
    ) == {"აიღო", "მივიღე"}
    assert wrong.analysis in fst.analyze("აიღო")


def test_inverted_irregular_forms_are_lexical_not_fitted():
    forms = [
        VerbForm(
            word,
            VerbAnalysis(
                "შეძლება",
                "verbal_noun",
                "შეეძლება",
                VerbFeatures("present", p, "singular", inverted=True),
            ),
        )
        for p, word in enumerate(("შემიძლია", "შეგიძლია", "შეუძლია"), 1)
    ]
    assert fit_rules(forms) == ()
    fst = VerbFST(forms)
    assert fst.analyze("შემიძლია")[0].features.person == 1
    assert fst.generate("შეძლება", screeve="present", person=2, number="plural") == ()


def test_fitting_can_predict_a_withheld_cell_but_abstains_on_conflict(receive):
    forms = rule_forms(receive)
    fitted = fit_rules(forms[:3])
    assert fitted
    assert "მივიღეთ" in VerbFST(rules=fitted).generate(
        "მიღება", screeve="aorist", person=1, number="plural"
    )
    assert fit_rules(forms[:2]) == ()
    conflicting = VerbForm("სხვა", forms[2].analysis)
    assert fit_rules([*forms, conflicting]) == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"person": True},
        {"person": 0},
        {"number": "Sing"},
        {"screeve": "past"},
        {"object_person": 4},
        {"object_role": "recipient"},
        {"inverted": 1},
    ],
)
def test_invalid_features_rejected(changes):
    values = {"screeve": "present", "person": 1, "number": "singular", **changes}
    with pytest.raises(ValueError):
        VerbFeatures(**values)


def test_empty_inventory_and_multiword_inputs_rejected(receive):
    with pytest.raises(ValueError):
        VerbFST()
    with pytest.raises(ValueError):
        VerbFST(rules=[receive]).analyze("ორი სიტყვა")
