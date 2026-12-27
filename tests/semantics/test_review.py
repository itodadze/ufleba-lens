"""Semantic reading checks written independently of graph equality fixtures."""

from tests import PROJECT_ROOT
from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.references import load_references


def node(result, label):
    return next(n.id for n in result.nodes if n.label == label)


def linked(result, source, relation, target):
    return any(
        e.source == source and e.target == target and e.relation == relation
        for e in result.edges
    )


def test_invalidity_targets_the_condition_and_relative_pronoun_refers_to_it(
    corpus_sentences,
):
    result = analyze(corpus_sentences["I03"])
    condition, guarantee = node(result, "პირობა"), node(result, "გარანტია")
    assert linked(result, node(result, "invalid"), "theme", condition)
    assert not linked(result, node(result, "invalid"), "theme", guarantee)
    assert linked(result, node(result, "რომელიც"), "coreference", condition)
    punct = {d.dependent: d.head for d in result.dependencies if d.relation == "punct"}
    assert punct[4] == punct[11] == 6


def test_confirmation_is_conditionally_required_with_distinct_actors(corpus_sentences):
    result = analyze(corpus_sentences["L06"])
    place, confirm = node(result, "place_order"), node(result, "confirm")
    recipient, provider = node(result, "მიმღები"), node(result, "მიმწოდებელი")
    assert recipient != provider
    assert linked(result, place, "agent", recipient)
    assert linked(result, confirm, "agent", provider)
    assert linked(result, node(result, "condition"), "antecedent", place)
    assert linked(
        result, node(result, "condition"), "consequent", node(result, "obligation")
    )
    assert linked(result, node(result, "მისი"), "coreference", node(result, "შეკვეთა"))
    assert linked(result, confirm, "timing", node(result, "immediate"))


def test_permission_holder_controls_both_consent_actions_and_method(corpus_sentences):
    result = analyze(corpus_sentences["L25"])
    holder, method = node(result, "სუბიექტი"), node(result, "ფორმა")
    for label in ["withdraw_consent", "give_consent"]:
        assert linked(result, node(result, label), "agent", holder)
        assert linked(result, node(result, label), "instrument", method)
    assert linked(result, node(result, "permission"), "holder", holder)
    assert linked(result, node(result, "რომლითაც"), "coreference", method)


def test_delivery_contrast_and_deadline_condition_are_preserved(corpus_sentences):
    result = analyze(corpus_sentences["L04"])
    delivery = node(result, "deliver")
    assert linked(result, delivery, "agent", node(result, "მოვაჭრე"))
    assert linked(result, delivery, "recipient", node(result, "მომხმარებელი"))
    assert linked(
        result, node(result, "condition"), "consequent", node(result, "deadline")
    )
    assert not linked(
        result, node(result, "condition"), "consequent", node(result, "obligation")
    )
    provided = next(n for n in result.nodes if n.label == "provide_other_terms")
    assert dict(provided.properties)["polarity"] == "negative"
    deps = {(d.head, d.dependent, d.relation) for d in result.dependencies}
    assert (
        (6, 15, "conj") in deps and (15, 9, "cc") in deps and (15, 11, "nmod") in deps
    )


def test_refusal_is_permitted_rather_than_reported_as_having_happened(corpus_sentences):
    result = analyze(corpus_sentences["L32"])
    buyer, seller = node(result, "მყიდველი"), node(result, "გამყიდველი")
    assert linked(result, node(result, "მას"), "coreference", buyer)
    assert not linked(result, node(result, "მას"), "coreference", seller)
    assert linked(
        result, node(result, "permission"), "scope", node(result, "refuse_receipt")
    )
    actual, prescribed = (
        node(result, "delivered_quantity"),
        node(result, "contractual_quantity"),
    )
    assert actual != prescribed
    assert linked(result, node(result, "less_than"), "left", actual)
    assert linked(result, node(result, "less_than"), "right", prescribed)
    receive = next(n for n in result.nodes if n.label == "receive")
    assert dict(receive.properties)["scope"] == "refusal_target"
    assert all(
        dict(n.properties)["actuality"] == "not_asserted"
        for n in result.nodes
        if n.kind == "predicate"
    )


def test_all_five_have_readable_reference_interpretations():
    records = load_references(PROJECT_ROOT)
    assert len(records) == 5 and all(len(r.explanation) >= 4 for r in records)
