"""Check contextual filtering separately from candidate generation and parsing."""

from pathlib import Path

import pytest

from ufleba_lens.corpus import load_corpus
from ufleba_lens.disambiguation import ModifierContext, WordAnalysis, disambiguate


@pytest.fixture
def case_candidates():
    return (
        WordAnalysis("გასაყიდი", "adjective", "nominative", "participle"),
        WordAnalysis("გასაყიდი", "adjective", "genitive", "participle"),
    )


@pytest.fixture
def part_of_speech_candidates():
    return (
        WordAnalysis("დამატებითი", "adjective", "dative"),
        WordAnalysis("დამატებით", "adverb"),
    )


@pytest.mark.parametrize("case", ["nominative", "genitive"])
def test_known_nominal_head_selects_adjective_case(case_candidates, case):
    result = disambiguate(
        case_candidates, context=ModifierContext(WordAnalysis("ფასი", "noun", case))
    )
    assert result.status == "resolved"
    assert result.candidates[0].case == case
    assert any(
        reason.startswith("attributive_case_agreement:") and case in reason
        for reason in result.explanations
    )


def test_nominal_head_selects_adjective(part_of_speech_candidates):
    result = disambiguate(
        part_of_speech_candidates,
        context=ModifierContext(WordAnalysis("გადასახადი", "noun", "dative")),
    )
    assert result.status == "resolved"
    assert result.candidates == (WordAnalysis("დამატებითი", "adjective", "dative"),)
    assert result.explanations[0].startswith("nominal_modifier:")


def test_participial_head_selects_adverb(part_of_speech_candidates):
    result = disambiguate(
        part_of_speech_candidates,
        context=ModifierContext(
            WordAnalysis("ჩამოჭრილი", "adjective", "genitive", "participle")
        ),
    )
    assert result.status == "resolved"
    assert result.candidates == (WordAnalysis("დამატებით", "adverb"),)
    assert result.explanations[0].startswith("participle_modifier:")


def test_rules_work_with_other_lexemes_not_sentence_or_word_lookups():
    candidates = (
        WordAnalysis("ახალი", "adjective", "nominative"),
        WordAnalysis("ახალი", "adjective", "genitive"),
    )
    result = disambiguate(
        candidates,
        context=ModifierContext(WordAnalysis("წიგნი", "noun", "genitive")),
    )
    assert result.candidates == (WordAnalysis("ახალი", "adjective", "genitive"),)
    assert result.status == "resolved"
    # The POS filter also accepts another lexical inventory without code changes.
    result = disambiguate(
        (
            WordAnalysis("პირდაპირი", "adjective", "dative"),
            WordAnalysis("პირდაპირ", "adverb"),
        ),
        context=ModifierContext(WordAnalysis("კავშირი", "noun", "dative")),
    )
    assert result.status == "resolved"
    assert result.candidates[0].lemma == "პირდაპირი"


def test_no_context_preserves_ambiguity_and_candidate_order(case_candidates):
    result = disambiguate(iter(case_candidates))
    assert result.status == "ambiguous"
    assert result.candidates == case_candidates
    assert result.explanations == ()


@pytest.mark.parametrize("case", [None, "dative", "instrumental"])
def test_missing_or_unsupported_head_case_does_not_force_case(case_candidates, case):
    result = disambiguate(
        case_candidates, context=ModifierContext(WordAnalysis("ნივთი", "noun", case))
    )
    assert result.status == "ambiguous"
    assert result.candidates == case_candidates
    assert not any(
        reason.startswith("attributive_case_agreement:")
        for reason in result.explanations
    )


def test_unspecified_candidate_case_is_retained(case_candidates):
    unspecified = WordAnalysis("გასაყიდი", "adjective", verb_form="participle")
    result = disambiguate(
        (*case_candidates, unspecified),
        context=ModifierContext(WordAnalysis("ფასი", "noun", "genitive")),
    )
    assert result.status == "ambiguous"
    assert result.candidates == (case_candidates[1], unspecified)


def test_unsupported_head_leaves_candidates_unchanged(part_of_speech_candidates):
    result = disambiguate(
        part_of_speech_candidates,
        context=ModifierContext(WordAnalysis("მიღება", "verb", verb_form="finite")),
    )
    assert result.status == "ambiguous"
    assert result.candidates == part_of_speech_candidates
    assert result.explanations == ()


def test_nominalized_participle_is_treated_as_a_nominal_head():
    candidates = (WordAnalysis("ახალი", "adjective"), WordAnalysis("კვლავ", "adverb"))
    result = disambiguate(
        candidates,
        context=ModifierContext(
            WordAnalysis("დაზარალებული", "noun", "nominative", "participle")
        ),
    )
    assert result.status == "resolved"
    assert result.candidates == candidates[:1]
    assert not any(
        reason.startswith("participle_modifier:") for reason in result.explanations
    )


def test_unsupported_candidate_inventory_is_preserved(case_candidates):
    candidates = (*case_candidates, WordAnalysis("გასაყიდი", "noun", "nominative"))
    result = disambiguate(
        candidates,
        context=ModifierContext(WordAnalysis("ფასი", "noun", "nominative")),
    )
    assert result.status == "ambiguous"
    assert result.candidates == candidates
    assert result.explanations == ()


def test_context_that_excludes_every_reading_reports_conflict():
    candidates = (WordAnalysis("გასაყიდი", "adjective", "genitive", "participle"),)
    result = disambiguate(
        candidates,
        context=ModifierContext(WordAnalysis("ფასი", "noun", "nominative")),
    )
    assert result.status == "conflict"
    assert result.candidates == ()
    assert result.explanations
    assert disambiguate(candidates).candidates == candidates


def test_empty_inventory_is_unknown_even_with_context():
    result = disambiguate(
        [], context=ModifierContext(WordAnalysis("ფასი", "noun", "nominative"))
    )
    assert result.status == "unknown"
    assert result.candidates == ()
    assert result.explanations == ()


def test_duplicate_readings_do_not_create_ambiguity(case_candidates):
    candidate = case_candidates[0]
    result = disambiguate((candidate, candidate))
    assert result.status == "resolved"
    assert result.candidates == (candidate,)


@pytest.mark.parametrize(
    "arguments",
    [{"candidates": ["გასაყიდი"]}, {"candidates": [], "context": "ფასი"}],
)
def test_api_rejects_unstructured_inputs(arguments):
    with pytest.raises(TypeError):
        disambiguate(**arguments)


@pytest.mark.parametrize(
    ("sentence_id", "target", "head_form", "head_component", "inventory"),
    [
        ("L01", "გასაყიდი", "ფასი", 0, "case_candidates"),
        ("L03", "გასაყიდი", "ფასის", 0, "case_candidates"),
        ("C33", "დამატებით", "გადასახადზე", 0, "part_of_speech_candidates"),
        ("C35", "დამატებით", "ჩამოჭრილი", 0, "part_of_speech_candidates"),
    ],
)
def test_supplied_corpus_context_selects_reference_reading(
    request, sentence_id, target, head_form, head_component, inventory
):
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    sentence = next(s for s in corpus["sentences"] if s["id"] == sentence_id)
    expected = next(t for t in sentence["tokens"] if t["form"] == target)["components"][
        0
    ]
    head = next(t for t in sentence["tokens"] if t["form"] == head_form)["components"][
        head_component
    ]
    # Head analyses and the modifier links are supplied reference context here.
    # This evaluates conditional filtering, not end-to-end parsing accuracy.
    context = ModifierContext(
        WordAnalysis(
            head["lemma"],
            head["part_of_speech"],
            head["features"].get("case"),
            head["features"].get("verb_form"),
        )
    )
    result = disambiguate(request.getfixturevalue(inventory), context=context)
    assert result.status == "resolved"
    assert result.candidates == (
        WordAnalysis(
            expected["lemma"],
            expected["part_of_speech"],
            expected["features"].get("case"),
            expected["features"].get("verb_form"),
        ),
    )
