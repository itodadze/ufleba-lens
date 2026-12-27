import numpy as np
import pytest

from tests.retrieval.factories import MatrixEncoder
from tests.retrieval.test_bm25 import passage
from ufleba_lens.retrieval.vector import VectorIndex


def test_cosine_is_calculated_from_normalized_vectors_and_keeps_sources():
    encoder = MatrixEncoder([[3, 4], [0, 2], [-1, 0]], [2, 0])
    documents = [passage(f"P00{i}", "საქონელი") for i in (1, 2, 3)]
    hits = VectorIndex(documents, encoder).search("სემანტიკური კითხვა")
    assert [h.passage.id for h in hits] == ["P001", "P002", "P003"]
    assert [h.score for h in hits] == pytest.approx([0.6, 0, -1])
    assert hits[0].to_dict()["vector_score"] == pytest.approx(0.6)
    assert hits[0].passage.source == documents[0].source
    assert not hits[0].matched_terms and hits[0].bm25_score is None


def test_query_does_not_need_any_shared_keyword_and_embeddings_are_reused():
    encoder = MatrixEncoder([[1, 0], [0, 1]], [0, 1])
    index = VectorIndex(
        [passage("P001", "გარანტია"), passage("P002", "თანხმობა")], encoder
    )
    assert index.search("ნებართვის გაუქმება")[0].passage.id == "P002"
    index.search("ნებართვის გაუქმება")
    assert len(encoder.document_calls) == len(encoder.query_calls) == 1
    assert encoder.document_calls[0] == ("\nგარანტია", "\nთანხმობა")


@pytest.mark.parametrize(
    "matrix",
    [
        [[0, 0]],
        [[float("nan"), 1]],
        [[float("inf"), 1]],
        [[1, 0], [0, 1]],
        [1, 0],
        [[]],
    ],
)
def test_invalid_document_vectors_fail_clearly(matrix):
    with pytest.raises(ValueError):
        VectorIndex([passage("P001", "ტექსტი")], MatrixEncoder(matrix, [1, 0]))


@pytest.mark.parametrize("query", [[0, 0], [float("nan"), 1], [1, 0, 0]])
def test_invalid_query_vectors_fail_clearly(query):
    index = VectorIndex([passage("P001", "ტექსტი")], MatrixEncoder([[1, 0]], query))
    with pytest.raises(ValueError):
        index.search("კითხვა")


def test_empty_queries_do_not_embed_and_ties_are_stable():
    encoder = MatrixEncoder([[1, 0], [1, 0]], [1, 0])
    index = VectorIndex([passage("P002", "ტექსტი"), passage("P001", "ტექსტი")], encoder)
    assert not index.search("?!") and not encoder.query_calls
    assert [h.passage.id for h in index.search("კითხვა")] == ["P001", "P002"]


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limits_are_rejected(limit):
    index = VectorIndex([passage("P001", "ტექსტი")], MatrixEncoder([[1, 0]], [1, 0]))
    with pytest.raises(ValueError):
        index.search("კითხვა", limit=limit)


def test_zero_or_duplicate_documents_are_rejected():
    for documents in [[], [passage("P001", "ერთი"), passage("P001", "ორი")]]:
        with pytest.raises(ValueError):
            VectorIndex(documents, MatrixEncoder(np.ones((len(documents), 2)), [1, 0]))
