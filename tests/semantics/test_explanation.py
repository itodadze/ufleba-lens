from itertools import permutations

import pytest

from tests.factories import modal_morphology
from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.nouns.fst import NounEntry, NounFST
from ufleba_lens.semantics.explanation import explain_graph
from ufleba_lens.semantics.raw import analyze_text


@pytest.fixture(scope="module")
def morphology():
    return modal_morphology()


@pytest.mark.parametrize(
    "order", list(permutations(("მომხმარებელს", "საქონელი", "მიაწოდოს")))
)
def test_obligation_roles_and_readable_output_survive_phrase_reordering(
    morphology, order
):
    text = "მოვაჭრე ვალდებულია " + " ".join(order) + "."
    result = analyze_text(text, morphology).to_dict()
    assert result["status"] == "supported"
    (row,) = explain_graph(result)["actions"]
    assert "მოვაჭრე" in row["Actor · მოქმედი პირი"]
    assert "საქონელი" in row["Object · ობიექტი"]
    assert "მომხმარებელს" in row["Recipient · მიმღები"]
    assert row["Status · სტატუსი"] == "Required · სავალდებულო"
    assert explain_graph(result)["qualifications"]


@pytest.mark.parametrize(
    "text",
    [
        "საქონელი მოვაჭრე მომხმარებელს ვალდებულია მიაწოდოს.",
        "მოვაჭრე საქონელი ვალდებულია მომხმარებელს მიაწოდოს.",
    ],
)
def test_two_potential_holders_are_not_resolved_by_noun_vocabulary(morphology, text):
    result = analyze_text(text, morphology).to_dict()
    assert result["status"] != "supported" and not result["nodes"]


def test_unrecognized_sentence_does_not_receive_an_invented_explanation(morphology):
    assert explain_graph(analyze_text("უცნობი.", morphology).to_dict()) == {
        "actions": [],
        "qualifications": [],
    }


def test_original_obligation_frame_still_accepts_a_new_holder_type(morphology):
    nouns = NounFST(
        [
            *morphology.nouns.entries,
            NounEntry("ორგანიზაცია", "ორგანიზაცია", "ორგანიზაცი", "vowel_a_truncating"),
        ]
    )
    engine = MorphologyAnalyzer(nouns, morphology.verbs, morphology.lexical)
    result = analyze_text(
        "ორგანიზაცია ვალდებულია პერსონალური მონაცემები დაიცვას.", engine
    ).to_dict()
    assert result["status"] == "supported"
    assert "ორგანიზაცია" in explain_graph(result)["actions"][0]["Actor · მოქმედი პირი"]
