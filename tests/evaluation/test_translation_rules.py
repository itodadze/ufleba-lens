import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.corpus import load_corpus
from ufleba_lens.evaluation.metrics import translation_scores
from ufleba_lens.evaluation.translation_rules import evaluate
from ufleba_lens.translation.datasets import load_checks


def test_report_separates_direction_sets_rejections_and_full_corpus_coverage():
    report = evaluate(PROJECT_ROOT)
    for group, count in (("development", 20), ("generalization", 12)):
        for direction in ("ka_to_en", "en_to_ka"):
            m = report["sets"][group][direction]["metrics"]
            assert (
                m["cases"]
                == m["translated"]
                == m["expected_slot_matches"]
                == m["reference_meaning_matches"]
                == count
            )
            assert 0 <= m["bleu"] <= 100.0001 and 0 <= m["chrf"] <= 100
            assert "version:" in m["bleu_signature"] and "nw:0" in m["chrf_signature"]
    assert report["rejections"]["matched"] == report["rejections"]["cases"] == 16
    assert report["corpus_coverage"]["total"] == 140
    assert set(report["corpus_coverage"]["supported_ids"]) == {
        "L02",
        "L04",
        "L11",
        "L14",
    }
    assert "not independent" in report["note"]
    assert "src/ufleba_lens/translation/transfer/georgian.py" in report["inputs"]


def test_empty_translations_stay_in_metric_denominators():
    refs = ["The trader must deliver the item.", "The consumer may request a refund."]
    exact = translation_scores(refs, refs)
    missing = translation_scores([refs[0], ""], refs)
    assert exact["bleu"] == pytest.approx(100)
    assert exact["chrf"] == 100
    assert missing["bleu"] < exact["bleu"] and missing["chrf"] < exact["chrf"]


def test_overlap_metrics_do_not_certify_preserved_negation():
    reference = (
        "The trader must deliver the goods to the consumer within 30 calendar days."
    )
    changed = (
        "The trader must not deliver the goods to the consumer within 30 calendar days."
    )
    scores = translation_scores([changed], [reference])
    assert scores["chrf"] > 80  # High overlap despite the reversed obligation.
    from ufleba_lens.translation.transfer.translator import parse

    assert parse(reference, "en").modality != parse(changed, "en").modality


@pytest.mark.parametrize("kind", ["changed_quote", "duplicate_id", "bad_direction"])
def test_bad_reference_provenance_and_labels_are_rejected(tmp_path, monkeypatch, kind):
    book = json.loads((PROJECT_ROOT / "data/translation/checks.json").read_text())
    if kind == "changed_quote":
        book["development"][3]["ka"] = "ნივთი ნაკლიანია."
    elif kind == "duplicate_id":
        book["generalization"][0]["id"] = book["development"][0]["id"]
    else:
        book["rejections"][0]["language"] = "fr"
    path = tmp_path / "data/translation/checks.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(book))
    corpus = load_corpus(PROJECT_ROOT / "data/corpus/annotated.json")
    monkeypatch.setattr(
        "ufleba_lens.translation.datasets.load_corpus", lambda path: corpus
    )
    with pytest.raises(ValueError):
        load_checks(tmp_path)
