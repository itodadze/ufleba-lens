"""Relevance filtering, source fidelity and explicit rejection diagnostics."""

import hashlib
import json
from dataclasses import replace

import pytest

from tests.retrieval.factories import MatrixEncoder
from tests.retrieval.test_bm25 import passage
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.evidence import (
    EvidenceIndex,
    EvidencePolicy,
    load_quality_config,
    passage_signals,
)
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.retrieval.vector import VectorIndex


def indexes():
    documents = [
        passage("P001", "გარანტია"),
        passage("P002", "სხვა თემა"),
        passage("P003", "შეკვეთა"),
    ]
    bm25 = BM25Index(documents)
    vector = VectorIndex(documents, MatrixEncoder([[1, 0], [0, 1], [0.6, 0.8]], [1, 0]))
    return bm25, vector


def test_policy_requires_keyword_coverage_or_both_semantic_signals():
    policy = EvidencePolicy(0.5, 0.84, 0.04)
    assert policy.accepts({"coverage": 0.5, "cosine": 0.1, "contrast": 0.0})
    assert policy.accepts({"coverage": 0.0, "cosine": 0.84, "contrast": 0.04})
    assert not policy.accepts({"coverage": 0.4, "cosine": 0.95, "contrast": 0.03})
    assert not policy.accepts({"coverage": 0.4, "cosine": 0.83, "contrast": 0.2})


def test_filter_removes_weak_neighbors_and_keeps_original_quotes_and_rank_scores():
    bm25, vector = indexes()
    raw = HybridIndex(bm25, vector)
    checked = EvidenceIndex(raw, bm25, vector, EvidencePolicy(0.5, 0.9, 0.1))
    result = checked.inspect("გარანტია უცნობი", limit=3)
    assert result["status"] == "matched" and len(result["hits"]) == 1
    assert result["hits"][0] == raw.search("გარანტია უცნობი")[0]
    assert result["hits"][0].passage.source.url == bm25.passages[0].source.url
    assert sum(c["accepted"] for c in result["checks"]) == 1


def test_no_relevant_evidence_does_not_expose_rejected_passages_as_hits():
    bm25, vector = indexes()
    checked = EvidenceIndex(vector, bm25, vector, EvidencePolicy(1, 1, 2))
    result = checked.inspect("გალაქტიკა")
    assert result["status"] == "insufficient"
    assert not result["hits"] and not checked.search("გალაქტიკა")
    assert result["checks"] and all(not r["accepted"] for r in result["checks"])


def test_signals_use_unique_query_terms_and_median_background():
    bm25, vector = indexes()
    signal = passage_signals("გარანტია გარანტია უცნობი", bm25, vector)["P001"]
    assert signal["coverage"] == 0.5
    assert signal["cosine"] == pytest.approx(1)
    assert signal["contrast"] == pytest.approx(0.4)


def test_empty_queries_limits_and_wrong_source_versions():
    bm25, vector = indexes()
    checked = EvidenceIndex(vector, bm25, vector, EvidencePolicy(0.5, 0.9, 0.1))
    assert not checked.search("")
    for limit in [0, True, 1.5]:
        with pytest.raises(ValueError):
            checked.inspect("გარანტია", limit=limit)
    changed = BM25Index([replace(p, text=p.text + " შეცვლილი") for p in bm25.passages])
    with pytest.raises(ValueError, match="same source passages"):
        EvidenceIndex(vector, changed, vector, checked.policy)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_coverage": -1},
        {"min_cosine": 2},
        {"min_contrast": -1},
        {"min_cosine": float("nan")},
        {"min_coverage": True},
    ],
)
def test_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        EvidencePolicy(
            **({"min_coverage": 0.5, "min_cosine": 0.8, "min_contrast": 0.02} | kwargs)
        )


def test_saved_settings_detect_changed_corpus_and_embedding_model(tmp_path):
    directory = tmp_path / "data/retrieval"
    directory.mkdir(parents=True)
    passages = directory / "passages.json"
    passages.write_text("snapshot")
    config = {
        "schema_version": "1.0",
        "bm25_weight": 3,
        "evidence_policy": {
            "min_coverage": 0.4,
            "min_cosine": 0.8,
            "min_contrast": 0.01,
        },
        "inputs": {"passages.json": hashlib.sha256(passages.read_bytes()).hexdigest()},
        "encoder": {"model_id": "test", "revision": "pinned"},
    }
    path = directory / "quality_config.json"
    path.write_text(json.dumps(config))
    assert load_quality_config(tmp_path)[0] == 3
    with pytest.raises(ValueError, match="Embedding model changed"):
        load_quality_config(
            tmp_path, encoder_metadata={"model_id": "other", "revision": "pinned"}
        )
    passages.write_text("different snapshot")
    with pytest.raises(ValueError, match="Passage data changed"):
        load_quality_config(tmp_path)
