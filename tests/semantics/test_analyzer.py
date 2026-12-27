"""Reference graphs plus new lexical, numeric and scope variations."""

import pytest

from tests import PROJECT_ROOT
from tests.semantics.conftest import variant
from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.references import load_references


@pytest.mark.parametrize(
    "reference", load_references(PROJECT_ROOT), ids=lambda r: r.sentence["id"]
)
def test_selected_sentences_match_authored_graphs(reference):
    result, expected = analyze(reference.sentence), reference.expected
    assert result.status == "supported" and not result.unattached_tokens
    assert set(result.dependencies) == set(expected.dependencies)
    assert set(result.nodes) == set(expected.nodes)
    assert set(result.edges) == set(expected.edges)
    assert {(d.tokens, d.interpretation) for d in result.decisions} == {
        (d.tokens, d.interpretation) for d in expected.decisions
    }
    assert all(
        dict(n.properties)["actuality"] == "not_asserted"
        for n in result.nodes
        if n.kind == "predicate"
    )


def test_relative_rule_generalizes_without_sentence_ids(corpus_sentences):
    sentence = variant(
        corpus_sentences["I03"],
        replacements=[
            (1, "დამატებითი", "დამატებითი"),
            (2, "ხელშეკრულების", "ხელშეკრულება"),
            (3, "მუხლი", "მუხლი"),
            (7, "მყიდველის", "მყიდველი"),
            (10, "ინტერესებს", "ინტერესი"),
        ],
    )
    result = analyze({"text": sentence["text"], "tokens": sentence["tokens"]})
    assert result.status == "supported"
    nodes = {n.id: n for n in result.nodes}
    assert nodes["e3"].label == "მუხლი" and nodes["e10"].label == "ინტერესი"
    assert any(
        e.source == "r5" and e.target == "e3" and e.relation == "coreference"
        for e in result.edges
    )


def test_second_reviewed_transitive_sense(corpus_sentences):
    result = analyze(
        variant(corpus_sentences["I03"], replacements=[(6, "არღვევს", "დარღვევა")])
    )
    assert result.status == "supported"
    assert next(n for n in result.nodes if n.id == "p6").label == "violate"


def test_relative_negation_does_not_negate_matrix(corpus_sentences):
    result = analyze(
        variant(corpus_sentences["I03"], insertions=[(6, "არ", "არ", "particle", {})])
    )
    assert result.status == "supported"
    predicates = {
        n.label: dict(n.properties) for n in result.nodes if n.kind == "predicate"
    }
    assert predicates["restrict"]["polarity"] == "negative"
    assert predicates["invalid"]["polarity"] == "positive"


def test_deadline_value_and_scoped_exception(corpus_sentences):
    result = analyze(variant(corpus_sentences["L04"], replacements=[(13, "15", "15")]))
    assert result.status == "supported"
    deadline = next(n for n in result.nodes if n.label == "deadline")
    assert dict(deadline.properties)["maximum"] == 15
    targets = [
        e.target
        for e in result.edges
        if e.source == "o17" and e.relation == "consequent"
    ]
    assert targets == [deadline.id] and "o2" not in targets


def test_removed_negation_changes_the_condition(corpus_sentences):
    result = analyze(variant(corpus_sentences["L04"], deletions=[21]))
    assert result.status == "supported"
    assert (
        dict(
            next(n for n in result.nodes if n.label == "provide_other_terms").properties
        )["polarity"]
        == "positive"
    )


def test_other_provider_retains_roles(corpus_sentences):
    result = analyze(
        variant(corpus_sentences["L06"], replacements=[(10, "გამწევმა", "გამწევი")])
    )
    assert result.status == "supported"
    provider = next(n for n in result.nodes if n.label == "გამწევი")
    assert any(
        e.source == "p19" and e.target == provider.id and e.relation == "agent"
        for e in result.edges
    )
    assert any(e.source == "r11" and e.target == "e4" for e in result.edges)


def test_comparison_keeps_quantities_distinct(corpus_sentences):
    result = analyze(corpus_sentences["L32"])
    left = next(
        e.target for e in result.edges if e.source == "o15" and e.relation == "left"
    )
    right = next(
        e.target for e in result.edges if e.source == "o15" and e.relation == "right"
    )
    assert left != right
    assert any(e.source == "r11" and e.target == "e1" for e in result.edges)
    assert not any(e.source == "r11" and e.target == "e10" for e in result.edges)


@pytest.mark.parametrize("sid", ["C04", "L02", "I20"])
def test_other_constructions_are_explicitly_unsupported(corpus_sentences, sid):
    result = analyze(corpus_sentences[sid])
    assert result.status in {"unsupported", "ambiguous"}
    assert not result.nodes and not result.edges and not result.dependencies


def test_competing_relative_antecedents_are_not_guessed(corpus_sentences):
    result = analyze(
        variant(
            corpus_sentences["I03"],
            insertions=[(4, "მუხლი", "მუხლი", "noun", {"case": "nominative"})],
        )
    )
    assert result.status == "ambiguous" and not result.nodes


def test_explicit_actor_blocks_subject_control(corpus_sentences):
    result = analyze(
        variant(
            corpus_sentences["L25"],
            insertions=[(12, "მოვაჭრემ", "მოვაჭრე", "noun", {"case": "ergative"})],
        )
    )
    assert result.status in {"unsupported", "ambiguous"} and not result.nodes


@pytest.mark.parametrize(
    "form,lemma,pos",
    [
        ("უნდა", "უნდა", "auxiliary_verb"),
        ("თუ", "თუ", "subordinating_conjunction"),
        ("და", "და", "coordinating_conjunction"),
    ],
)
def test_extra_scope_operators_are_not_ignored(corpus_sentences, form, lemma, pos):
    result = analyze(
        variant(corpus_sentences["I03"], insertions=[(12, form, lemma, pos, {})])
    )
    assert result.status in {"unsupported", "ambiguous"} and not result.nodes


def test_other_method_does_not_get_same_method_meaning(corpus_sentences):
    assert not analyze(
        variant(corpus_sentences["L25"], replacements=[(8, "სხვა", "სხვა")])
    ).nodes


def test_negation_inside_participle_does_not_attach_to_finite_verb(corpus_sentences):
    result = analyze(
        variant(corpus_sentences["I03"], insertions=[(9, "არ", "არ", "particle", {})])
    )
    assert not result.nodes and result.status in {"unsupported", "ambiguous"}


def test_negative_necessity_scope_is_not_forced_to_prohibition(corpus_sentences):
    result = analyze(
        variant(corpus_sentences["L06"], insertions=[(18, "არ", "არ", "particle", {})])
    )
    assert not result.nodes and result.status in {"unsupported", "ambiguous"}


def test_entire_reviewed_corpus_is_accepted_without_retokenizing_it(corpus_sentences):
    for sentence in corpus_sentences.values():
        result = analyze(sentence)
        result.validate()
        if result.status in {"unsupported", "ambiguous"}:
            assert not result.nodes and not result.dependencies


def test_electronic_means_and_commercial_context_survive_semantic_composition(
    corpus_sentences,
):
    result = analyze(corpus_sentences["L06"])
    assert any(
        e.source == "e6" and e.target == "v5" and e.relation == "attribute"
        for e in result.edges
    )
    assert next(n for n in result.nodes if n.id == "v5").label == "ელექტრონული"
    result = analyze(corpus_sentences["I03"])
    assert any(
        e.source == "e3" and e.target == "e2" and e.relation == "nominal_modifier"
        for e in result.edges
    )
    assert next(n for n in result.nodes if n.id == "e2").label == "გარანტია"
    assert next(n for n in result.nodes if n.id == "v1").label == "კომერციული"
