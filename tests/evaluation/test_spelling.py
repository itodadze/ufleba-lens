"""Metric bookkeeping and malformed/overlapping correction-reference checks."""

from types import SimpleNamespace

import pytest

from ufleba_lens.evaluation.spelling import evaluate_cases
from ufleba_lens.spelling.models import CheckResult, Issue, Suggestion


def test_detection_and_correction_metrics_count_false_alarms_separately():
    bad = "ნივტთი"
    clean = "ნივთი"
    suggestion = Suggestion(clean, 1.0, 1, 0.0)
    checker = SimpleNamespace(
        check=lambda text, **kwargs: CheckResult(
            text,
            (
                Issue(
                    "spelling.unknown",
                    "spelling",
                    0,
                    len(text),
                    text,
                    "test",
                    (suggestion,),
                ),
            ),
        )
    )
    cases = [
        {
            "id": "bad",
            "category": "spelling",
            "text": bad,
            "corrected": clean,
            "edits": [
                {"start": 0, "end": len(bad), "original": bad, "replacement": clean}
            ],
        },
        {
            "id": "clean",
            "category": "control",
            "text": clean,
            "corrected": clean,
            "edits": [],
        },
    ]
    report = evaluate_cases(checker, cases, training_texts=[clean])
    assert (
        report["true_positives"],
        report["false_positives"],
        report["false_negatives"],
    ) == (1, 1, 0)
    assert report["precision"] == 0.5 and report["recall"] == 1.0
    assert report["correction_top1_rate"] == 1.0
    assert report["clean_controls_with_false_alarm"] == 1
    assert report["training_sentence_overlap_ids"] == ["bad", "clean"]


def test_evaluation_uses_actual_proposal_order_not_secondary_score():
    checker = SimpleNamespace(
        check=lambda text, **kwargs: CheckResult(
            text,
            (
                Issue(
                    "spelling.unknown",
                    "spelling",
                    0,
                    1,
                    text,
                    "test",
                    (Suggestion("ბ", -1, 1, 0), Suggestion("გ", 10, 2, 10)),
                ),
            ),
        )
    )
    case = {
        "id": "x",
        "category": "test",
        "text": "ა",
        "corrected": "ბ",
        "edits": [{"start": 0, "end": 1, "original": "ა", "replacement": "ბ"}],
    }
    assert evaluate_cases(checker, [case])["correction_top1_rate"] == 1.0
    case["corrected"] = "სხვა"
    with pytest.raises(ValueError):
        evaluate_cases(checker, [case])
