"""Simple modal constructions: full roles, scope and deliberate abstention."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests import PROJECT_ROOT
from tests.factories import modal_morphology
from ufleba_lens.evaluation.semantics import _coverage_differences
from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.raw import analyze_text

CASES = json.loads((PROJECT_ROOT / "data/semantics/coverage_cases.json").read_text())[
    "cases"
]


@pytest.fixture(scope="module")
def morphology():
    return modal_morphology()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_authored_scope_and_role_expectations(morphology, case):
    graph = analyze_text(case["text"], morphology).analysis.validate()
    assert not _coverage_differences(graph, case["expected"])
    if case["expected"]["status"] == "supported":
        assert not graph.unattached_tokens
        assert all(
            dict(n.properties)["actuality"] == "not_asserted"
            for n in graph.nodes
            if n.kind == "predicate"
        )
    else:
        assert not graph.nodes and not graph.dependencies and not graph.edges


def test_unknown_or_conflicting_screeve_is_not_selected_by_surface_guessing(morphology):
    text = CASES[0]["text"]

    def readings(form):
        return tuple(
            replace(a, features=tuple((k, v) for k, v in a.features if k != "screeve"))
            for a in morphology.analyze_word(form)
        )

    assert (
        analyze_text(text, SimpleNamespace(analyze_word=readings)).analysis.status
        == "unsupported"
    )


def test_optative_alternative_is_selected_against_an_aorist_homonym(morphology):
    def readings(form):
        values = morphology.analyze_word(form)
        if form == "მიაწოდოს":
            return (
                *values,
                replace(
                    values[0],
                    features=tuple(
                        sorted(
                            {**dict(values[0].features), "screeve": "aorist"}.items()
                        )
                    ),
                ),
            )
        return values

    result = analyze_text(CASES[6]["text"], SimpleNamespace(analyze_word=readings))
    assert result.analysis.status == "supported"
    action = next(t for t in result.morphology if t.form == "მიაწოდოს")
    assert {action.analyses[i].feature("screeve") for i in action.compatible} == {
        "optative"
    }


def test_local_modifier_survives_as_an_attribute(morphology):
    graph = analyze_text(CASES[10]["text"], morphology).analysis
    assert any(
        e.relation == "attribute"
        and next(n.label for n in graph.nodes if n.id == e.target) == "პერსონალური"
        for e in graph.edges
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_mtavruli_casing_preserves_scope_and_original_surfaces(morphology, case):
    text = case["text"].upper()
    result = analyze_text(text, morphology)
    assert not _coverage_differences(result.analysis, case["expected"])
    assert "".join(result.analysis.token_forms) == "".join(text.split())


def test_reviewed_morphology_can_supply_the_same_optative_constraint(corpus_sentences):
    sentence = deepcopy(corpus_sentences["L04"])
    sentence["tokens"] = [*sentence["tokens"][:5], sentence["tokens"][-1]]
    for i, token in enumerate(sentence["tokens"], 1):
        token["id"] = i
    sentence["text"] = " ".join(t["form"] for t in sentence["tokens"])
    for token in sentence["tokens"]:
        for part in token["components"]:
            if part["features"].get("verb_form") == "finite":
                part["features"]["screeve"] = (
                    "optative" if part["part_of_speech"] == "verb" else "present"
                )
    graph = analyze(sentence)
    assert graph.rule == "simple_obligation" and graph.status == "supported"
