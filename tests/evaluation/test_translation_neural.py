import json
from collections import Counter
from types import SimpleNamespace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.translation_neural import evaluate
from ufleba_lens.translation.benchmark import load_benchmark


def test_frozen_benchmark_has_broad_corpus_provenance_and_separate_splits():
    book = load_benchmark(PROJECT_ROOT)
    assert Counter(c["split"] for c in book["cases"]) == {
        "development": 8,
        "evaluation": 32,
    }
    corpus_ids = [c["corpus_id"] for c in book["cases"] if c["corpus_id"]]
    assert len(corpus_ids) == 36 and {s[0] for s in corpus_ids} == {"L", "I", "S", "C"}
    assert "not official" in book["note"]


def test_fresh_final_check_is_disjoint_from_the_inspected_diagnostic_set():
    first = load_benchmark(PROJECT_ROOT)
    final = load_benchmark(PROJECT_ROOT, "final_checks.json")
    assert len(final["cases"]) == 20
    assert {c["split"] for c in final["cases"]} == {"evaluation"}
    assert not {c["corpus_id"] for c in first["cases"]} & {
        c["corpus_id"] for c in final["cases"]
    }
    assert Counter(c["corpus_id"][0] for c in final["cases"]) == {
        "L": 5,
        "I": 5,
        "S": 5,
        "C": 5,
    }


def test_final_only_report_does_not_invent_a_development_group():
    book = load_benchmark(PROJECT_ROOT, "final_checks.json")
    refs = {(c["ka"], "ka"): c["en"] for c in book["cases"]}
    refs.update({(c["en"], "en"): c["ka"] for c in book["cases"]})
    model = SimpleNamespace(
        translate=lambda text, source, target: refs[text, source], metadata={}
    )
    report = evaluate(PROJECT_ROOT, model, benchmark_name="final_checks.json")
    assert set(report["sets"]) == {"evaluation"} and len(report["cases"]) == 40
    assert all(
        group["neural"]["cases"] == 20
        for group in report["sets"]["evaluation"].values()
    )


def test_evaluator_passes_only_sources_and_keeps_empty_outputs_in_denominators(
    tmp_path,
):
    book = load_benchmark(PROJECT_ROOT)
    refs = {(c["ka"], "ka"): c["en"] for c in book["cases"]}
    refs.update({(c["en"], "en"): c["ka"] for c in book["cases"]})
    calls = []

    def predict(text, source, target):
        calls.append((text, source, target))
        return "" if text == book["cases"][8]["ka"] else refs[text, source]

    model = SimpleNamespace(
        translate=predict, metadata={"revision": "test", "num_beams": 4}
    )
    cache = tmp_path / "predictions.json"
    report = evaluate(PROJECT_ROOT, model, cache_path=cache)
    assert len(calls) == 80 and len(report["cases"]) == 80
    m = report["sets"]["evaluation"]["ka_to_en"]["neural"]
    assert m["cases"] == 32 and m["nonempty_outputs"] == 31
    assert m["chrf"] < 100
    # Identical configuration reuses predictions; changed configuration does not.
    evaluate(PROJECT_ROOT, model, cache_path=cache)
    assert len(calls) == 80
    model.metadata["revision"] = "changed"
    evaluate(PROJECT_ROOT, model, cache_path=cache)
    assert len(calls) == 160
    assert report["identity"]["benchmark_sha256"]


@pytest.mark.parametrize("kind", ["quote", "duplicate", "split", "empty"])
def test_bad_benchmark_is_rejected(tmp_path, monkeypatch, kind):
    book = json.loads((PROJECT_ROOT / "data/translation/benchmark.json").read_text())
    if kind == "quote":
        book["cases"][0]["ka"] = "Changed Georgian source"
    elif kind == "duplicate":
        book["cases"][1]["id"] = book["cases"][0]["id"]
    elif kind == "split":
        book["cases"][0]["split"] = "train"
    else:
        book["cases"][0]["en"] = ""
    path = tmp_path / "data/translation/benchmark.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(book))
    from ufleba_lens.corpus import load_corpus

    corpus = load_corpus(PROJECT_ROOT / "data/annotation_trial.json")
    monkeypatch.setattr(
        "ufleba_lens.translation.benchmark.load_corpus", lambda p: corpus
    )
    with pytest.raises(ValueError):
        load_benchmark(tmp_path)
