"""Source corrections affect spelling membership, without inventing morphology."""

import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.spelling.distance import CandidateIndex
from ufleba_lens.spelling.lexical_reviews import load_reviews


def test_sourced_reviews_are_disjoint_and_loaded_from_project_data():
    accepted, rejected = load_reviews(
        PROJECT_ROOT / "data/spelling/lexical_reviews.json"
    )
    assert "გაიყო" in accepted and "განცხდება" in rejected
    assert not accepted & rejected


@pytest.mark.parametrize(
    "book",
    [
        {},
        {"accepted_forms": {}, "rejected_forms": []},
        {"accepted_forms": [{"form": "ნივთი"}], "rejected_forms": []},
        {
            "accepted_forms": [
                {"form": "abc", "reference": "https://example.org", "note": "reviewed"}
            ],
            "rejected_forms": [],
        },
        {
            "accepted_forms": [
                {"form": "ნივთი", "reference": "https://example.org", "note": ""}
            ],
            "rejected_forms": [],
        },
        {
            "accepted_forms": [
                {"form": "ნივთი", "reference": "missing URL", "note": "reviewed"}
            ],
            "rejected_forms": [],
        },
    ],
)
def test_malformed_reviews_are_rejected(tmp_path, book):
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps(book))
    with pytest.raises((ValueError, TypeError)):
        load_reviews(path)


def test_duplicate_or_contradictory_reviews_are_rejected(tmp_path):
    row = {"form": "ნივთი", "reference": "https://example.org", "note": "reviewed"}
    path = tmp_path / "reviews.json"
    for accepted, rejected in [([row, row], []), ([row], [row])]:
        path.write_text(
            json.dumps({"accepted_forms": accepted, "rejected_forms": rejected})
        )
        with pytest.raises(ValueError):
            load_reviews(path)


def test_reviewed_spellings_override_dictionary_membership(checker):
    reviewed = SpellChecker(
        checker.morphology,
        checker.index,
        checker.language_model,
        accepted_forms={"გაიყო"},
        rejected_forms={"ნივთი"},
    )
    assert not reviewed.readings("გაიყო")  # Spelling acceptance is not a POS claim.
    assert not reviewed.check("გაიყო").issues
    assert not reviewed.readings(
        "ნივთი"
    )  # Quarantined readings cannot trigger grammar.
    (issue,) = reviewed.check("ნივთი").issues
    assert issue.rule_id == "spelling.variant"
    assert all(s.replacement != "ნივთი" for s in issue.suggestions)
    assert all(
        s.replacement != "ნივთი"
        for i in reviewed.check("ნივთთი").issues
        for s in i.suggestions
    )
    with pytest.raises(ValueError):
        SpellChecker(
            checker.morphology,
            checker.index,
            checker.language_model,
            accepted_forms={"ნივთი"},
            rejected_forms={"ნივთი"},
        )


def test_reviewed_valid_form_can_be_a_candidate_without_a_guessed_paradigm(checker):
    reviewed = SpellChecker(
        checker.morphology,
        CandidateIndex(["გაიყო"]),
        checker.language_model,
        accepted_forms={"გაიყო"},
    )
    (issue,) = reviewed.check("გაიყყო").issues
    assert issue.suggestions[0].replacement == "გაიყო"
