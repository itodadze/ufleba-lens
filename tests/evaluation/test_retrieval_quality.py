import json

import pytest

from tests.retrieval.factories import MatrixEncoder
from tests.retrieval.test_bm25 import passage
from ufleba_lens.evaluation import retrieval_quality as quality
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.vector import VectorIndex


def setup_data(tmp_path):
    directory = tmp_path / "data/retrieval"
    directory.mkdir(parents=True)
    rows = {
        "queries.json": [
            {"id": "dev", "query": "გარანტია", "relevant_passage_ids": ["P001"]}
        ],
        "paraphrase_queries.json": [
            {"id": "paraphrase", "query": "შეკვეთა", "relevant_passage_ids": ["P002"]}
        ],
        "calibration_negatives.json": [
            {"id": "negative", "query": "ასტრონომია", "relevant_passage_ids": []}
        ],
        "fresh_queries.json": [
            {"id": "unseen", "query": "გალაქტიკა", "relevant_passage_ids": []}
        ],
    }
    for name, cases in rows.items():
        (directory / name).write_text(
            json.dumps(
                {"schema_version": "1.0", "note": "Test query split", "queries": cases}
            )
        )
    (directory / "passages.json").write_text("fixture snapshot")
    documents = [passage("P001", "გარანტია"), passage("P002", "შეკვეთა")]
    bm25 = BM25Index(documents)
    vector = VectorIndex(documents, MatrixEncoder([[1, 0], [0, 1]], [1, 1]))
    return directory, bm25, vector


def test_selection_never_reads_fresh_query_labels(monkeypatch, tmp_path):
    directory, bm25, vector = setup_data(tmp_path)
    original = quality._queries

    def development_only(path, ids):
        assert path.name != "fresh_queries.json", "Holdout leaked into tuning"
        return original(path, ids)

    monkeypatch.setattr(quality, "_queries", development_only)
    config = quality.select_settings(tmp_path, bm25, vector)
    assert config["selection"]["positive_cases"] == 2
    assert config["selection"]["negative_cases"] == 1
    assert config["inputs"]["fresh_queries.json"]
    assert not (directory / "quality_config.json").exists()


def test_verification_keeps_settings_fixed_and_detects_changed_holdout(tmp_path):
    directory, bm25, vector = setup_data(tmp_path)
    config = quality.select_settings(tmp_path, bm25, vector)
    path = directory / "quality_config.json"
    path.write_text(json.dumps(config))
    before = path.read_bytes()
    report = quality.verify_settings(tmp_path, bm25, vector)
    assert report["fresh"]["checked_hybrid"]["metrics"]["no_match_checks_passed"] == 1
    assert path.read_bytes() == before
    fresh = directory / "fresh_queries.json"
    fresh.write_text(fresh.read_text() + " ")
    with pytest.raises(ValueError, match="Fresh-query labels changed"):
        quality.verify_settings(tmp_path, bm25, vector)
