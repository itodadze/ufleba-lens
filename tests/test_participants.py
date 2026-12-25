"""Check omitted agreement roles and polite-plural interpretations."""

from pathlib import Path

import pytest

from ufleba_lens.corpus import load_corpus
from ufleba_lens.morphology import Agreement, analyze_verb
from ufleba_lens.participants import (
    AddressReading,
    OmittedParticipant,
    infer_omitted_participants,
    interpret_address,
)


def test_omitted_participants_preserve_correlated_sender_recipient_readings():
    result = infer_omitted_participants(analyze_verb("გამოგიგზავნეთ"))
    assert result.status == "ambiguous"
    pairs = {
        (reading[0].agreement, reading[1].agreement) for reading in result.candidates
    }
    assert pairs == {
        (Agreement(1, "singular"), Agreement(2, "plural")),
        (Agreement(1, "plural"), Agreement(2, "singular")),
        (Agreement(1, "plural"), Agreement(2, "plural")),
    }


def test_supplied_singular_speaker_context_narrows_the_omission_reading():
    verb = analyze_verb("გამოგიგზავნეთ", subject=Agreement(1, "singular"))
    result = infer_omitted_participants(verb)
    assert result.status == "resolved"
    assert result.candidates == (
        (
            OmittedParticipant("subject", Agreement(1, "singular")),
            OmittedParticipant("indirect_object", Agreement(2, "plural")),
        ),
    )


def test_expressed_roles_are_not_recovered_as_missing():
    verb = analyze_verb(
        "გამოგიგზავნით",
        subject=Agreement(1, "plural"),
        indirect_object=Agreement(2, "plural"),
    )
    result = infer_omitted_participants(verb, expressed_roles=("subject",))
    assert result.candidates == (
        (OmittedParticipant("indirect_object", Agreement(2, "plural")),),
    )
    assert infer_omitted_participants(
        verb, expressed_roles=("subject", "indirect_object")
    ).candidates == ((),)


@pytest.mark.parametrize("form", ["მიმიღია", "ჩამომეჭრა"])
def test_omission_uses_verb_specific_roles_rather_than_a_prefix_guess(form):
    result = infer_omitted_participants(analyze_verb(form))
    assert result.status == "resolved"
    if form == "მიმიღია":
        assert result.candidates == (
            (OmittedParticipant("subject", Agreement(1, "singular")),),
        )
    else:
        assert result.candidates == (
            (
                OmittedParticipant("subject", Agreement(3, "singular")),
                OmittedParticipant("indirect_object", Agreement(1, "singular")),
            ),
        )


def test_unsupported_and_conflicting_verb_analyses_do_not_invent_participants():
    unknown = infer_omitted_participants(analyze_verb("უცნობია"))
    conflict = infer_omitted_participants(
        analyze_verb("გამოგიგზავნით", subject=Agreement(3, "singular"))
    )
    assert unknown.status == "unknown"
    assert conflict.status == "conflict"
    assert unknown.candidates == conflict.candidates == ()


def test_plural_second_person_preserves_headcount_and_register_alternatives():
    result = interpret_address(Agreement(2, "plural"))
    assert result.status == "ambiguous"
    assert set(result.candidates) == {
        AddressReading("one", True),
        AddressReading("multiple", False),
        AddressReading("multiple", True),
    }


def test_known_politeness_alone_does_not_establish_single_addressee():
    result = interpret_address(Agreement(2, "plural"), polite=True)
    assert result.status == "ambiguous"
    assert {c.addressees for c in result.candidates} == {"one", "multiple"}


def test_omitted_recipient_feeds_address_analysis_without_inventing_headcount():
    verb = analyze_verb("გამოგიგზავნეთ", subject=Agreement(1, "singular"))
    omitted = infer_omitted_participants(verb)
    recipient = next(
        participant
        for participant in omitted.candidates[0]
        if participant.role == "indirect_object"
    )
    address = interpret_address(recipient.agreement, polite=True)
    assert address.status == "ambiguous"
    assert set(address.candidates) == {
        AddressReading("one", True),
        AddressReading("multiple", True),
    }


def test_known_single_addressee_selects_polite_plural():
    result = interpret_address(Agreement(2, "plural"), addressees="one")
    assert result.status == "resolved"
    assert result.candidates == (AddressReading("one", True),)


def test_familiar_plural_selects_multiple_addressees():
    assert interpret_address(Agreement(2, "plural"), polite=False).candidates == (
        AddressReading("multiple", False),
    )


def test_incompatible_address_hints_report_conflict():
    result = interpret_address(Agreement(2, "plural"), polite=False, addressees="one")
    assert result.status == "conflict"
    assert result.candidates == ()


def test_familiar_singular_and_non_second_person_agreement():
    assert interpret_address(Agreement(2, "singular")).candidates == (
        AddressReading("one", False),
    )
    assert interpret_address(Agreement(1, "plural")).status == "unknown"


def test_corpus_request_uses_recipient_agreement_not_institutional_subject():
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    sentence = next(s for s in corpus["sentences"] if s["id"] == "C07")
    component = next(t for t in sentence["tokens"] if t["form"] == "გთხოვთ")[
        "components"
    ][0]
    features = component["features"]
    subject = Agreement(features["person"], features["number"])
    recipient = Agreement(
        features["indirect_object_person"], features["indirect_object_number"]
    )
    assert interpret_address(subject).status == "unknown"
    assert interpret_address(recipient).status == "ambiguous"
    assert interpret_address(recipient, polite=True, addressees="one").candidates == (
        AddressReading("one", True),
    )
