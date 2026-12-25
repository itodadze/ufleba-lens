"""Verify case-frame roles with supplied clause boundaries and head analyses."""

from itertools import permutations
from pathlib import Path

import pytest

from ufleba_lens.corpus import load_corpus
from ufleba_lens.disambiguation import WordAnalysis
from ufleba_lens.syntax import (
    Dependency,
    NounPhrase,
    Predicate,
    RoleAssignment,
    analyze_clause,
    analyze_ordered_clause,
)


def phrase(phrase_id, text, lemma, case, part_of_speech="noun"):
    return NounPhrase(phrase_id, text, WordAnalysis(lemma, part_of_speech, case))


def analyze(phrases, screeve="aorist", verb_class="class_1_transitive"):
    return analyze_clause(phrases, verb_class=verb_class, screeve=screeve)


@pytest.mark.parametrize("screeve", ["present", "future"])
def test_series_one_uses_nominative_subject_and_dative_object(screeve):
    seller = phrase(1, "გამყიდველი", "გამყიდველი", "nominative")
    item = phrase(2, "ნივთს", "ნივთი", "dative")
    result = analyze([seller, item], screeve)
    assert result.status == "resolved"
    assert result.candidates == (RoleAssignment(seller, item),)
    assert f"class_1_{screeve}:" in result.explanations[0]


@pytest.mark.parametrize("screeve", ["aorist", "optative"])
def test_series_two_uses_ergative_subject_and_nominative_object(screeve):
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    item = phrase(2, "ნივთი", "ნივთი", "nominative")
    result = analyze([seller, item], screeve)
    assert result.status == "resolved"
    assert result.candidates == (RoleAssignment(seller, item),)
    assert "subject requires ergative" in result.explanations[0]
    assert "direct object requires nominative" in result.explanations[0]


def test_role_assignment_is_independent_of_phrase_order():
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    item = phrase(2, "თეთრი დინამიკი", "დინამიკი", "nominative")
    for order in permutations([seller, item]):
        assert analyze(order).candidates == (RoleAssignment(seller, item),)


def test_rules_accept_other_lexemes_and_proper_noun_heads():
    actor = phrase(1, "ნინომ", "ნინო", "ergative", "proper_noun")
    item = phrase(2, "წიგნი", "წიგნი", "nominative")
    result = analyze([item, actor])
    assert result.status == "resolved"
    assert result.candidates == (RoleAssignment(actor, item),)


def test_multiple_datives_preserve_object_recipient_ambiguity():
    seller = phrase(1, "გამყიდველი", "გამყიდველი", "nominative")
    item = phrase(2, "ნივთს", "ნივთი", "dative")
    recipient = phrase(3, "მომხმარებელს", "მომხმარებელი", "dative")
    result = analyze([seller, item, recipient], "present")
    assert result.status == "ambiguous"
    assert set(result.candidates) == {
        RoleAssignment(seller, item),
        RoleAssignment(seller, recipient),
    }
    assert result.explanations[-1].startswith("competing_phrases:")


def test_multiple_ergative_phrases_do_not_force_a_subject():
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    courier = phrase(2, "კურიერმა", "კურიერი", "ergative")
    item = phrase(3, "შეკვეთა", "შეკვეთა", "nominative")
    result = analyze([seller, courier, item])
    assert result.status == "ambiguous"
    assert set(result.candidates) == {
        RoleAssignment(seller, item),
        RoleAssignment(courier, item),
    }


def test_identical_text_is_not_collapsed_across_phrase_occurrences():
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    first = phrase(2, "ნივთი", "ნივთი", "nominative")
    second = phrase(3, "ნივთი", "ნივთი", "nominative")
    result = analyze([seller, first, second])
    assert result.status == "ambiguous"
    assert {candidate.direct_object.id for candidate in result.candidates} == {2, 3}


@pytest.mark.parametrize("missing_role", ["subject", "direct_object", "both"])
def test_missing_phrases_return_partial_assignments(missing_role):
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    item = phrase(2, "ნივთი", "ნივთი", "nominative")
    subject = None if missing_role in {"subject", "both"} else seller
    direct_object = None if missing_role in {"direct_object", "both"} else item
    result = analyze([p for p in [subject, direct_object] if p is not None])
    assert result.status == "incomplete"
    assert result.candidates == (RoleAssignment(subject, direct_object),)
    assert any(reason.startswith("missing_") for reason in result.explanations)


def test_missing_case_is_not_guessed_from_suffix_or_remaining_role():
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", None)
    item = phrase(2, "ნივთი", "ნივთი", "nominative")
    result = analyze([seller, item])
    assert result.status == "incomplete"
    assert result.candidates == ()
    assert result.explanations[-1].startswith("missing_case:")


@pytest.mark.parametrize(
    ("verb_class", "screeve"),
    [
        ("class_2_intransitive", "aorist"),
        ("class_4_indirect", "present"),
        ("class_1_transitive", "first_perfect"),
        ("class_1_transitive", "past"),
    ],
)
def test_unsupported_patterns_do_not_receive_the_ergative_rule(verb_class, screeve):
    result = analyze([], screeve=screeve, verb_class=verb_class)
    assert result.status == "unknown"
    assert result.candidates == ()
    assert result.explanations == ("unsupported_class_or_screeve",)


def test_pronoun_heads_are_explicitly_outside_scope():
    actor = phrase(1, "მან", "ის", "ergative", "pronoun")
    item = phrase(2, "ნივთი", "ნივთი", "nominative")
    result = analyze([actor, item])
    assert result.status == "unknown"
    assert result.candidates == ()


def test_duplicate_phrase_ids_are_rejected():
    seller = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    item = phrase(1, "ნივთი", "ნივთი", "nominative")
    with pytest.raises(ValueError, match="IDs must be unique"):
        analyze([seller, item])


@pytest.mark.parametrize("phrase_id", [True, 0, "1"])
def test_phrase_occurrences_require_positive_integer_ids(phrase_id):
    with pytest.raises(ValueError, match="positive integer"):
        phrase(phrase_id, "ნივთი", "ნივთი", "nominative")


def test_clause_api_rejects_raw_text_as_an_analysis():
    with pytest.raises(TypeError, match="NounPhrase"):
        analyze(["გამყიდველმა"])


@pytest.mark.parametrize(
    (
        "sentence_id",
        "screeve",
        "subject_form",
        "subject_text",
        "object_form",
        "object_text",
    ),
    [
        ("C04", "aorist", "კურიერმა", "კურიერმა", "შეკვეთა", "შეკვეთა"),
        ("C06", "aorist", "გამყიდველმა", "გამყიდველმა", "დინამიკი", "თეთრი დინამიკი"),
        (
            "C08",
            "aorist",
            "გამყიდველმა",
            "გამყიდველმა",
            "პროდუქტი",
            "შეკვეთილი პროდუქტი",
        ),
        (
            "L06",
            "future",
            "მიმღები",
            "მომსახურების მიმღები",
            "შეკვეთას",
            "შეკვეთას",
        ),
        (
            "L06",
            "optative",
            "მიმწოდებელმა",
            "მომსახურების მიმწოდებელმა",
            "მიღება",
            "მისი მიღება",
        ),
    ],
)
def test_supplied_corpus_clause_context_identifies_roles(
    sentence_id, screeve, subject_form, subject_text, object_form, object_text
):
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    sentence = next(s for s in corpus["sentences"] if s["id"] == sentence_id)
    phrases = []
    for phrase_id, head_form, text in [
        (1, subject_form, subject_text),
        (2, object_form, object_text),
    ]:
        head = next(t for t in sentence["tokens"] if t["form"] == head_form)[
            "components"
        ][0]
        phrases.append(
            NounPhrase(
                phrase_id,
                text,
                WordAnalysis(
                    head["lemma"],
                    head["part_of_speech"],
                    head["features"].get("case"),
                    head["features"].get("verb_form"),
                ),
            )
        )
    # Boundaries, head analyses, class, and screeve are supplied reference input.
    # Only case-frame role assignment is evaluated, not end-to-end parsing.
    result = analyze(reversed(phrases), screeve)
    assert result.status == "resolved"
    assert result.candidates == (RoleAssignment(phrases[0], phrases[1]),)
    assert result.candidates[0].subject.text == subject_text
    assert result.candidates[0].direct_object.text == object_text


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_c06_subject_object_verb_orders_have_identical_dependency_graphs(order):
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    sentence = next(s for s in corpus["sentences"] if s["id"] == "C06")
    heads = {
        token["form"]: token["components"][0]
        for token in sentence["tokens"]
        if token["form"] in {"გამყიდველმა", "დინამიკი"}
    }
    # These are controlled rearrangements of the C06 clause, not six additional
    # corpus records. Phrase boundaries and grammatical facts remain supplied.
    units = (
        NounPhrase(
            1,
            "გამყიდველმა",
            WordAnalysis(
                heads["გამყიდველმა"]["lemma"],
                "noun",
                heads["გამყიდველმა"]["features"]["case"],
            ),
        ),
        NounPhrase(
            2,
            "თეთრი დინამიკი",
            WordAnalysis(
                heads["დინამიკი"]["lemma"],
                "noun",
                heads["დინამიკი"]["features"]["case"],
            ),
        ),
        Predicate(3, "გამომიგზავნა", "class_1_transitive", "aorist"),
    )
    result = analyze_ordered_clause(units[index] for index in order)
    assert result.status == "resolved"
    assert result.predicate == units[2]
    assert result.candidates == (RoleAssignment(units[0], units[1]),)
    assert result.dependencies == (
        (Dependency(3, 1, "subject"), Dependency(3, 2, "direct_object")),
    )
    assert result == analyze_ordered_clause(units)


@pytest.mark.parametrize(
    ("screeve", "subject_text", "subject_case", "object_text", "object_case", "verb"),
    [
        ("present", "ავტორი", "nominative", "წიგნს", "dative", "წერს"),
        ("future", "ავტორი", "nominative", "წიგნს", "dative", "დაწერს"),
        ("aorist", "ავტორმა", "ergative", "წიგნი", "nominative", "დაწერა"),
        ("optative", "ავტორმა", "ergative", "წიგნი", "nominative", "დაწეროს"),
    ],
)
def test_order_invariance_uses_grammatical_patterns_across_screeves(
    screeve, subject_text, subject_case, object_text, object_case, verb
):
    units = (
        phrase(10, subject_text, "ავტორი", subject_case),
        phrase(20, object_text, "წიგნი", object_case),
        Predicate(30, verb, "class_1_transitive", screeve),
    )
    expected = analyze_ordered_clause(units)
    assert expected.status == "resolved"
    assert expected.dependencies == (
        (Dependency(30, 10, "subject"), Dependency(30, 20, "direct_object")),
    )
    for order in permutations(units):
        assert analyze_ordered_clause(order) == expected


def test_moving_the_verb_does_not_resolve_competing_dative_phrases():
    units = (
        phrase(1, "გამყიდველი", "გამყიდველი", "nominative"),
        phrase(2, "ნივთს", "ნივთი", "dative"),
        phrase(3, "მომხმარებელს", "მომხმარებელი", "dative"),
        Predicate(4, "უგზავნის", "class_1_transitive", "present"),
    )
    expected = analyze_ordered_clause(units)
    assert expected.status == "ambiguous"
    assert expected.dependencies == (
        (Dependency(4, 1, "subject"), Dependency(4, 2, "direct_object")),
        (Dependency(4, 1, "subject"), Dependency(4, 3, "direct_object")),
    )
    for order in permutations(units):
        assert analyze_ordered_clause(order) == expected


def test_partial_role_assignment_has_only_supported_dependency_links():
    actor = phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")
    predicate = Predicate(2, "გამომიგზავნა", "class_1_transitive", "aorist")
    result = analyze_ordered_clause([predicate, actor])
    assert result.status == "incomplete"
    assert result.dependencies == ((Dependency(2, 1, "subject"),),)


def test_missing_case_stays_unresolved_in_every_constituent_order():
    units = (
        phrase(1, "გამყიდველმა", "გამყიდველი", None),
        phrase(2, "ნივთი", "ნივთი", "nominative"),
        Predicate(3, "გამომიგზავნა", "class_1_transitive", "aorist"),
    )
    for order in permutations(units):
        result = analyze_ordered_clause(order)
        assert result.status == "incomplete"
        assert result.dependencies == ()


def test_phrase_only_api_does_not_invent_a_predicate_node():
    result = analyze([phrase(1, "გამყიდველმა", "გამყიდველი", "ergative")])
    assert result.predicate is None
    assert result.dependencies == ()


def test_ordered_clause_without_a_predicate_is_incomplete():
    result = analyze_ordered_clause([phrase(1, "ნივთი", "ნივთი", "nominative")])
    assert result.status == "incomplete"
    assert result.predicate is None
    assert result.dependencies == ()
    assert result.explanations[0].startswith("missing_predicate:")


def test_multiple_predicates_require_explicit_clause_segmentation():
    result = analyze_ordered_clause(
        [
            Predicate(1, "შევუკვეთე", "class_1_transitive", "aorist"),
            Predicate(2, "გამომიგზავნა", "class_1_transitive", "aorist"),
        ]
    )
    assert result.status == "unknown"
    assert result.dependencies == ()
    assert result.explanations[0].startswith("multiple_predicates:")


def test_predicate_and_noun_phrase_ids_must_be_distinct():
    with pytest.raises(ValueError, match="constituent IDs must be unique"):
        analyze_ordered_clause(
            [
                phrase(1, "გამყიდველმა", "გამყიდველი", "ergative"),
                Predicate(1, "გამომიგზავნა", "class_1_transitive", "aorist"),
            ]
        )


def test_ordered_clause_rejects_unanalyzed_raw_words():
    with pytest.raises(TypeError, match="NounPhrase or Predicate"):
        analyze_ordered_clause(["გამყიდველმა", "ნივთი", "გამომიგზავნა"])


def test_unsupported_predicate_frame_produces_no_dependency_graph():
    result = analyze_ordered_clause(
        [
            phrase(1, "ნივთი", "ნივთი", "nominative"),
            Predicate(2, "დაზიანდა", "class_2_intransitive", "aorist"),
        ]
    )
    assert result.status == "unknown"
    assert result.dependencies == ()
