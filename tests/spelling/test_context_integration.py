"""The application uses full FST readings for participant/address diagnostics."""

from ufleba_lens.semantics.context import inspect_context


def test_sender_recipient_alternatives_stay_paired_and_polite_plural_is_uncertain(
    checker,
):
    result = inspect_context(checker.morphology.analyze_text("გამოგიგზავნით."))
    (verb,) = result["verbs"]
    assert verb["status"] == "ambiguous"
    assert all(
        a["subject"]["person"] == 1 and a["indirect_object"]["person"] == 2
        for a in verb["alternatives"]
    )
    plural = [
        address
        for a in verb["alternatives"]
        if a["indirect_object"]["grammatical_number"] == "plural"
        for address in a["address"]
        if address["role"] == "indirect_object"
    ]
    assert plural and all(
        a["possible_real_counts"] == ["one", "multiple"] for a in plural
    )


def test_explicit_speaker_narrows_agreement_without_inventing_identity(checker):
    (verb,) = inspect_context(checker.morphology.analyze_text("მე გამოგიგზავნით."))[
        "verbs"
    ]
    assert verb["explicit_pronouns"] == ["მე"]
    assert all(
        a["subject"] == {"person": 1, "grammatical_number": "singular"}
        for a in verb["alternatives"]
    )


def test_reference_candidates_preserve_ambiguity_instead_of_nearest_noun_guess(checker):
    # The fixture supplies a real possessive-pronoun analysis and two nouns.
    result = inspect_context(
        checker.morphology.analyze_text("მომხმარებელი მოვაჭრე მისი ნივთი.")
    )
    (reference,) = result["references"]
    assert reference["status"] == "ambiguous"
    assert [c["form"] for c in reference["candidates"]] == ["მომხმარებელი", "მოვაჭრე"]


def test_no_antecedent_stays_unresolved(checker):
    (reference,) = inspect_context(checker.morphology.analyze_text("მისი ნივთი."))[
        "references"
    ]
    assert reference["status"] == "unresolved" and not reference["candidates"]


def test_quoted_mentions_do_not_become_reference_candidates(checker):
    result = inspect_context(
        checker.morphology.analyze_text("„მომხმარებელი“ მისი ნივთი.")
    )
    assert result["references"][0]["status"] == "unresolved"
