from dataclasses import replace

import pytest

from tests.retrieval.factories import MatrixEncoder
from tests.retrieval.test_bm25 import passage
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.retrieval.vector import VectorIndex


def indexes():
    documents = [passage("P001", "გარანტია"), passage("P002", "სხვა თემა")]
    return BM25Index(documents), VectorIndex(
        documents, MatrixEncoder([[0, 1], [1, 0]], [1, 0])
    )


def test_reciprocal_rank_fusion_preserves_each_signal_without_adding_raw_scores():
    bm25, vectors = indexes()
    index = HybridIndex(bm25, vectors)
    hits = index.search("გარანტია")
    first, second = hits
    assert first.passage.id == "P001"
    assert first.score == pytest.approx(1 / 61 + 1 / 62)
    assert second.score == pytest.approx(1 / 61)
    assert first.bm25_rank == 1 and first.vector_rank == 2
    assert first.bm25_score == bm25.search("გარანტია")[0].score
    assert first.vector_score == 0 and second.vector_score == 1
    assert second.bm25_score is None
    assert len({h.passage.id for h in hits}) == len(hits)


def test_hybrid_can_retrieve_vector_neighbors_without_lexical_overlap():
    bm25, vectors = indexes()
    hits = HybridIndex(bm25, vectors).search("ნებართვის გაუქმება")
    assert hits[0].passage.id == "P002" and hits[0].bm25_rank is None
    assert not hits[0].matched_terms


def test_weighted_rank_fusion_changes_contributions_without_mixing_score_scales():
    bm25, vectors = indexes()
    hit = HybridIndex(bm25, vectors, bm25_weight=3).search("გარანტია")[0]
    assert hit.score == pytest.approx(3 / 61 + 1 / 62)
    assert hit.bm25_score == bm25.search("გარანტია")[0].score
    assert HybridIndex(bm25, vectors, bm25_weight=3).metadata["bm25_weight"] == 3


@pytest.mark.parametrize("weight", [0, -1, True, float("nan"), float("inf")])
def test_invalid_weights_are_rejected(weight):
    bm25, vectors = indexes()
    with pytest.raises(ValueError):
        HybridIndex(bm25, vectors, bm25_weight=weight)


def test_fusion_rejects_different_passage_versions_even_if_ids_match():
    bm25, vectors = indexes()
    changed = replace(bm25.passages[0], text="შეცვლილი ციტატა")
    with pytest.raises(ValueError, match="same source passages"):
        HybridIndex(BM25Index([changed, bm25.passages[1]]), vectors)


def test_blank_query_and_limits():
    bm25, vectors = indexes()
    index = HybridIndex(bm25, vectors)
    assert not index.search("")
    assert index.search("გარანტია", limit=1) == index.search("გარანტია")[:1]
    for limit in [0, True, 1.5]:
        with pytest.raises(ValueError):
            index.search("გარანტია", limit=limit)


@pytest.mark.parametrize(
    "kwargs",
    [{"rrf_k": 0}, {"rrf_k": True}, {"candidate_limit": 0}, {"candidate_limit": 1.5}],
)
def test_invalid_fusion_parameters_are_rejected(kwargs):
    bm25, vectors = indexes()
    with pytest.raises(ValueError):
        HybridIndex(bm25, vectors, **kwargs)
