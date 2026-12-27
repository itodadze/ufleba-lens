"""Actual FST composition plus adversarial contextual-selection checks."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.factories import meaning_morphology
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.semantics.raw import analyze_text

TEXT = "კომერციული გარანტიის პირობა, რომელიც ზღუდავს მომხმარებლის კანონით დადგენილ უფლებებს, ბათილია."


@pytest.fixture(scope="module")
def morphology():
    return meaning_morphology()


def override(morphology, word, transform):
    return SimpleNamespace(
        analyze_word=lambda form: (
            transform(morphology.analyze_word(form))
            if form == word
            else morphology.analyze_word(form)
        )
    )


def test_raw_text_passes_through_real_fsts_without_reviewed_annotations(
    morphology, monkeypatch
):
    def forbidden(*args):
        raise AssertionError("Raw parsing must not read corpus annotations or answers")

    monkeypatch.setattr("ufleba_lens.semantics.analyzer.annotated_words", forbidden)
    monkeypatch.setattr("ufleba_lens.semantics.references.load_corpus", forbidden)
    result = analyze_text(TEXT, morphology)
    graph = result.analysis
    assert graph.status == "supported"
    assert graph.input_mode == "automatic_fst" and not graph.unattached_tokens
    assert any(
        e.source == "r5" and e.target == "e3" and e.relation == "coreference"
        for e in graph.edges
    )
    assert result.complete and result.checked == result.combinations
    for token in result.morphology:
        assert TEXT[token.start : token.end] == token.form
        assert token.compatible


def test_new_entities_and_a_second_verb_sense_need_no_sentence_id(morphology):
    text = (
        TEXT.replace("კომერციული", "დამატებითი")
        .replace("პირობა", "მუხლი")
        .replace("ზღუდავს", "არღვევს")
    )
    graph = analyze_text(text, morphology).analysis
    assert graph.status == "supported"
    assert next(n for n in graph.nodes if n.id == "e3").label == "მუხლი"
    assert next(n for n in graph.nodes if n.id == "p6").label == "violate"


def test_local_negation_preserves_matrix_polarity(morphology):
    result = analyze_text(TEXT.replace("ზღუდავს", "არ ზღუდავს"), morphology)
    assert result.analysis.status == "supported"
    predicates = {
        n.label: dict(n.properties)
        for n in result.analysis.nodes
        if n.kind == "predicate"
    }
    assert predicates["restrict"]["polarity"] == "negative"
    assert predicates["invalid"]["polarity"] == "positive"


def test_irrelevant_features_remain_alternatives_not_fake_single_readings(morphology):
    result = analyze_text(TEXT, morphology).to_dict()
    adjective = result["morphology"][0]
    assert adjective["selection"] == "alternatives_remain"
    assert len(adjective["compatible_indices"]) > 1
    assert {
        adjective["analyses"][i]["features"]["case"]
        for i in adjective["compatible_indices"]
    } >= {"nominative", "genitive", "instrumental"}


def test_context_rejects_a_competing_wrong_case(morphology):
    def alternatives(values):
        return (replace(values[0], features=(("case", "nominative"),)), *values)

    result = analyze_text(TEXT, override(morphology, "უფლებებს", alternatives))
    assert result.analysis.status == "supported"
    token = next(t for t in result.morphology if t.form == "უფლებებს")
    assert {token.analyses[i].feature("case") for i in token.compatible} == {"dative"}


def test_an_argument_reading_with_a_bound_copula_is_not_accepted(morphology):
    from ufleba_lens.morphology.models import SurfaceComponent

    def alternatives(values):
        copula = replace(
            values[0],
            features=tuple(
                sorted({**dict(values[0].features), "copula_person": 3}.items())
            ),
            components=(
                SurfaceComponent("უფლებებს", "უფლება", "noun"),
                SurfaceComponent("", "ყოფნა", "auxiliary_verb"),
            ),
        )
        return (*values, copula)

    result = analyze_text(TEXT, override(morphology, "უფლებებს", alternatives))
    assert result.analysis.status == "supported"
    token = next(t for t in result.morphology if t.form == "უფლებებს")
    assert all(
        token.analyses[i].feature("copula_person") is None for i in token.compatible
    )


def test_meaning_disagreement_returns_no_graph_even_if_one_reading_works(morphology):
    def alternatives(values):
        return (*values, replace(values[0], lemma="დარღვევა"))

    result = analyze_text(TEXT, override(morphology, "ზღუდავს", alternatives))
    assert result.analysis.status == "ambiguous"
    assert not result.analysis.nodes and not result.analysis.dependencies
    assert not any(t.compatible for t in result.morphology)


@pytest.mark.parametrize(
    "text", [TEXT.replace("პირობა", "უცნობპირობა"), "", " ", "პირობა."]
)
def test_unknown_empty_and_unsupported_inputs_are_explained(morphology, text):
    result = analyze_text(text, morphology)
    assert result.analysis.status == "unsupported"
    assert result.analysis.notes and not result.analysis.nodes


def test_partial_attachment_does_not_become_raw_text_success(morphology):
    extra = MorphAnalysis.create("ზედმეტი", "adverb")
    engine = override(morphology, "ზედმეტი", lambda values: (extra,))
    result = analyze_text(TEXT.replace("ბათილია", "ზედმეტი ბათილია"), engine)
    assert result.analysis.status == "unsupported" and not result.analysis.nodes


def test_search_budget_never_silently_discards_alternatives(morphology):
    engine = override(
        morphology,
        "ზღუდავს",
        lambda values: (*values, replace(values[0], lemma="დარღვევა")),
    )
    result = analyze_text(TEXT, engine, max_combinations=1)
    assert result.analysis.status == "ambiguous"
    assert result.combinations > 1 and result.checked == 0 and not result.complete
    assert not result.analysis.nodes


def test_candidate_order_does_not_change_the_graph(morphology):
    reversed_engine = SimpleNamespace(
        analyze_word=lambda form: tuple(reversed(morphology.analyze_word(form)))
    )
    assert (
        analyze_text(TEXT, morphology).analysis
        == analyze_text(TEXT, reversed_engine).analysis
    )


@pytest.mark.parametrize("evidence", ["source_form_of", "source_spelling_variant"])
def test_weak_source_entries_cannot_alone_license_a_graph(morphology, evidence):
    engine = override(
        morphology,
        "ზღუდავს",
        lambda values: tuple(replace(v, evidence=evidence) for v in values),
    )
    result = analyze_text(TEXT, engine)
    assert result.analysis.status == "unsupported"
    assert "No usable FST reading" in result.analysis.notes[0]


@pytest.mark.parametrize(
    "option,value",
    [("max_combinations", 0), ("max_tokens", 0), ("max_combinations", True)],
)
def test_invalid_limits_fail_clearly(morphology, option, value):
    with pytest.raises(ValueError):
        analyze_text(TEXT, morphology, **{option: value})


def test_token_limit_is_checked_before_morphology():
    engine = SimpleNamespace(
        analyze_word=lambda word: pytest.fail("Limit must run first")
    )
    assert analyze_text(TEXT, engine, max_tokens=2).analysis.status == "unsupported"
