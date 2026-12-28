import pytest

from tests.retrieval.factories import MatrixEncoder
from tests.retrieval.test_bm25 import passage
from ufleba_lens.retrieval.background import BackgroundSpace
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.evidence import (
    EvidenceIndex,
    EvidencePolicy,
    passage_signals,
)
from ufleba_lens.retrieval.vector import VectorIndex


def test_unseen_topic_words_are_not_zero_weighted():
    docs = [
        passage("A", "ვადა დღე გარანტია"),
        passage("B", "ვადა დღე შეკვეთა"),
        passage("C", "ვადა დღე საფასური"),
    ]
    bm25 = BM25Index(docs)
    vector = VectorIndex(docs, MatrixEncoder([[1, 0], [0, 1], [0.5, 0.5]], [1, 0]))
    signal = passage_signals("ვადა დღე შვებულება", bm25, vector)["A"]
    assert signal["coverage"] > signal["weighted_coverage"]
    assert bm25.inverse_document_frequency(
        "შვებულება"
    ) > bm25.inverse_document_frequency("დღე")


def test_shared_generic_words_cannot_bypass_the_weighted_gate():
    policy = EvidencePolicy(0.4, 0.8, 0.03, 0.5, 0.65)
    signal = {
        "coverage": 0.8,
        "weighted_coverage": 0.2,
        "cosine": 0.7,
        "contrast": 0.01,
    }
    assert not policy.accepts(signal)
    assert policy.accepts({**signal, "cosine": 0.85, "contrast": 0.05})


def test_lexical_route_can_require_semantic_compatibility():
    policy = EvidencePolicy(0.4, 0.8, 0.03, 0.5, 0.65)
    assert not policy.accepts(
        {"coverage": 1, "weighted_coverage": 1, "cosine": 0.2, "contrast": 0}
    )


@pytest.mark.parametrize("value", [True, -1, 1.1, float("nan")])
def test_invalid_weighted_threshold_is_rejected(value):
    with pytest.raises(ValueError):
        EvidencePolicy(0.4, 0.8, 0.03, min_weighted_coverage=value)


def test_optional_semantic_support_floor_cannot_be_bypassed_by_cosine():
    policy = EvidencePolicy(0.5, 0.8, 0.03, 0.6, 0.65, 0.2)
    signal = {"coverage": 0, "weighted_coverage": 0.1, "cosine": 0.99, "contrast": 0.1}
    assert not policy.accepts(signal)
    assert policy.accepts({**signal, "weighted_coverage": 0.2})


def test_support_ranking_preserves_source_objects_and_original_scores():
    docs = [passage("A", "ვადა"), passage("B", "ვადა გარანტია")]
    bm25 = BM25Index(docs)
    vector = VectorIndex(docs, MatrixEncoder([[1, 0], [0.8, 0.6]], [1, 0]))
    base = vector.search("ვადა გარანტია")
    assert base[0].passage.id == "A"
    checked = EvidenceIndex(
        vector, bm25, vector, EvidencePolicy(0, -1, 0, prioritize_weighted_support=True)
    )
    hits = checked.search("ვადა გარანტია")
    assert [h.passage.id for h in hits] == ["B", "A"]
    assert {h.passage.id: h for h in hits} == {h.passage.id: h for h in base}


def test_background_comparison_uses_passage_prefix_and_caches_query_vectors():
    encoder = MatrixEncoder([[3, 0], [0, 2]], [3, 4])
    background = BackgroundSpace(encoder, ("absent topic one", "absent topic two"))
    assert background.similarity("question") == pytest.approx(0.8)
    assert background.similarity("question") == pytest.approx(0.8)
    assert encoder.document_calls == [("absent topic one", "absent topic two")]
    assert encoder.query_calls == [("question",)]


def test_nearer_negative_example_rejects_even_strong_keyword_overlap():
    policy = EvidencePolicy(
        0.4, 0.8, 0.02, background_queries=("absent topic",), min_background_margin=0
    )
    signal = {"coverage": 1, "cosine": 0.9, "contrast": 0.1, "background_margin": -0.01}
    assert not policy.accepts(signal)
    assert policy.accepts({**signal, "background_margin": 0.01})


@pytest.mark.parametrize("examples", ["topic", [""], [1]])
def test_invalid_background_examples_are_rejected(examples):
    with pytest.raises(ValueError, match="nonempty examples"):
        EvidencePolicy(0.4, 0.8, 0.02, background_queries=examples)
