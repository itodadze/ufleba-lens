"""Test agreement filtering with explicitly supplied eligible antecedents."""

from pathlib import Path

import pytest

from ufleba_lens.coreference import Mention, resolve_reference
from ufleba_lens.corpus import load_corpus
from ufleba_lens.morphology import Agreement


def test_single_known_eligible_mention_is_selected_conditionally():
    recipient = Mention(1, "მომსახურების მიმღები", Agreement(3, "singular"))
    result = resolve_reference("მისთვის", [recipient])
    assert result.status == "resolved"
    assert result.candidates == (recipient,)


def test_same_agreement_preserves_both_mentions_without_a_nearest_heuristic():
    seller = Mention(1, "მოვაჭრე", Agreement(3, "singular"))
    recipient = Mention(2, "მომსახურების მიმღები", Agreement(3, "singular"))
    for mentions in [(seller, recipient), (recipient, seller)]:
        result = resolve_reference("მისთვის", mentions)
        assert result.status == "ambiguous"
        assert set(result.candidates) == {seller, recipient}


def test_unknown_agreement_is_retained_instead_of_excluded():
    known = Mention(1, "მოვაჭრე", Agreement(3, "singular"))
    unknown = Mention(2, "მონაწილე", None)
    assert resolve_reference("მის", [known, unknown]).status == "ambiguous"
    result = resolve_reference("მის", [unknown])
    assert result.status == "incomplete"
    assert result.candidates == (unknown,)


def test_plural_reference_filters_by_antecedent_number_not_gender_or_case():
    singular = Mention(1, "მომხმარებელს", Agreement(3, "singular"))
    plural = Mention(2, "მონაცემთა", Agreement(3, "plural"))
    result = resolve_reference("მათი", [singular, plural])
    assert result.status == "resolved"
    assert result.candidates == (plural,)


def test_first_person_mention_does_not_match_third_person_reference():
    result = resolve_reference("მისი", [Mention(1, "მე", Agreement(1, "singular"))])
    assert result.status == "unresolved"
    assert result.candidates == ()


def test_missing_antecedents_are_not_invented():
    assert resolve_reference("მისთვის", []).status == "unresolved"


def test_unsupported_reflexive_remains_unknown():
    assert resolve_reference("თავისი", []).status == "unknown"


def test_duplicate_mention_ids_are_rejected():
    mention = Mention(1, "მომხმარებელი", Agreement(3, "singular"))
    with pytest.raises(ValueError, match="IDs must be unique"):
        resolve_reference("მისთვის", [mention, mention])


@pytest.mark.parametrize(
    ("sentence_id", "pronoun", "head_form", "text"),
    [
        ("L19", "მისთვის", "მიმღებს", "მომსახურების მიმღებს"),
        ("L20", "მის", "სუბიექტს", "მონაცემთა სუბიექტს"),
    ],
)
def test_corpus_reference_with_supplied_eligible_mention_pool(
    sentence_id, pronoun, head_form, text
):
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    sentence = next(s for s in corpus["sentences"] if s["id"] == sentence_id)
    assert pronoun in [t["form"] for t in sentence["tokens"]]
    head = next(t for t in sentence["tokens"] if t["form"] == head_form)["components"][
        0
    ]
    # Eligible antecedents and their grammatical features are reference input;
    # mention detection/binding/discourse resolution are not evaluated here.
    mention = Mention(1, text, Agreement(3, head["features"]["number"]))
    result = resolve_reference(pronoun, [mention])
    assert result.status == "resolved"
    assert result.candidates == (mention,)
