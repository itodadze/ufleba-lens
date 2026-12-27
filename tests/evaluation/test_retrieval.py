"""Check retrieval metrics against explicit relevant-ID sets and a failure case."""

import json

import pytest

from tests import PROJECT_ROOT
from tests.factories import meaning_morphology
from tests.retrieval.factories import MatrixEncoder
from tests.retrieval.test_bm25 import passage
from ufleba_lens.evaluation.retrieval import _queries, evaluate, evaluate_index
from ufleba_lens.retrieval.bm25 import BM25Index


def test_recall_and_reciprocal_rank_are_calculated_independently():
    index = BM25Index(
        [
            passage("P001", "გარანტია"),
            passage("P002", "გარანტია"),
            passage("P003", "ნივთი"),
        ]
    )
    cases = [
        {"id": "A", "query": "გარანტია", "relevant_passage_ids": ["P002"]},
        {"id": "B", "query": "ნივთი", "relevant_passage_ids": ["P001", "P003"]},
        {"id": "C", "query": "უცნობი", "relevant_passage_ids": []},
    ]
    metrics = evaluate_index(index, cases, limit=2)["metrics"]
    assert metrics["hit_at_1"] == 0.5
    assert metrics["recall_at_2"] == 0.75
    assert metrics["mrr_at_2"] == 0.75
    assert metrics["no_match_checks_passed"] == 1


def test_missing_relevant_passage_is_counted_as_a_miss():
    report = evaluate_index(
        BM25Index([passage("P001", "გარანტია")]),
        [{"id": "A", "query": "უცნობი", "relevant_passage_ids": ["P001"]}],
    )
    assert report["metrics"]["hit_at_1"] == 0
    assert report["metrics"]["recall_at_5"] == 0
    assert report["metrics"]["mrr_at_5"] == 0


def test_project_report_separates_surface_and_lemma_search():
    report = evaluate(PROJECT_ROOT, morphology=meaning_morphology())
    assert report["passages"] == 20
    assert set(report["modes"]) == {"surface", "fst_lemmas"}
    assert report["modes"]["surface"]["metrics"]["relevant_query_count"] == 17
    assert "not independent" in report["note"]
    assert "data/retrieval/queries.json" in report["inputs"]


def test_vector_comparison_is_separate_and_does_not_hide_out_of_domain_neighbors():
    encoder = MatrixEncoder([[1, i + 1] for i in range(20)], [1, 1])
    report = evaluate(PROJECT_ROOT, morphology=meaning_morphology(), encoder=encoder)
    assert set(report["modes"]) == {"surface", "fst_lemmas", "vector", "hybrid"}
    assert (
        report["modes"]["vector"]["parameters"]["encoder"]["model_id"]
        == "explicit-test-vectors"
    )
    assert (
        report["paraphrases"]["modes"]["hybrid"]["metrics"]["relevant_query_count"] == 8
    )
    assert report["modes"]["vector"]["metrics"]["no_match_checks_passed"] == 0
    assert report["modes"]["surface"]["metrics"]["no_match_checks_passed"] == 1


@pytest.mark.parametrize("relevant", [["MISSING"], ["P001", "P001"], "P001", [None]])
def test_bad_relevance_labels_are_rejected(tmp_path, relevant):
    path = tmp_path / "queries.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "queries": [
                    {"id": "A", "query": "გარანტია", "relevant_passage_ids": relevant}
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="Relevant passage IDs"):
        _queries(path, {"P001"})
