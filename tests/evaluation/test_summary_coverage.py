import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.summary_coverage import (
    attainable_units,
    evaluate_cases,
    load_round,
)
from ufleba_lens.retrieval.passages import load_passages


@pytest.fixture(scope="module")
def passages():
    return load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )


def test_new_round_has_disjoint_query_families_and_exact_source_anchors(passages):
    _, book = load_round(PROJECT_ROOT, passages)
    assert len([c for c in book["cases"] if c["split"] == "development"]) == 8
    assert len([c for c in book["cases"] if c["split"] == "validation"]) == 8


def test_budget_bound_distinguishes_infeasible_requests(passages):
    _, book = load_round(PROJECT_ROOT, passages)
    cases = {c["id"]: c for c in book["cases"]}
    assert attainable_units(cases["D_CONSENT_2"], passages) == 2
    assert attainable_units(cases["D_CONSENT_4"], passages) == 4
    assert attainable_units(cases["D_ORDER_1"], passages) == 1


def test_alternative_sources_do_not_require_repeating_the_same_fact(passages):
    passage = next(p for p in passages if p.id == "P001")
    other = next(p for p in passages if p.id == "P042")
    case = {
        "id": "toy",
        "split": "development",
        "query": "გარანტია",
        "passage_ids": [passage.id, other.id],
        "relevant_passage_ids": [passage.id, other.id],
        "reference": passage.text,
        "target_sentences": 1,
        "required_units": [
            {
                "id": "extra",
                "alternatives": [
                    {
                        "passage_id": passage.id,
                        "text": passage.text.split(".")[0] + ".",
                    },
                    {"passage_id": other.id, "text": other.text},
                ],
            }
        ],
    }
    report = evaluate_cases([case], passages)
    assert report["sets"]["development"]["information_units"]["covered"] == 1
    assert len(report["cases"][0]["covered_units"]) == 1


def test_changed_frozen_source_annotation_is_rejected(tmp_path, passages):
    protocol_path = PROJECT_ROOT / "data/summarization/coverage_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    target = tmp_path / "data/summarization"
    target.mkdir(parents=True)
    (target / "coverage_protocol.json").write_text(json.dumps(protocol))
    (target / "coverage_checks.json").write_text("{}")
    with pytest.raises(ValueError, match="references or protected reports changed"):
        load_round(tmp_path, passages)
