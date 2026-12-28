import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.corpus import load_corpus
from ufleba_lens.fol.examples import load_examples


def test_practice_sentences_and_quoted_corpus_evidence_have_distinct_provenance():
    examples = load_examples(PROJECT_ROOT)
    assert len(examples) == 5
    quoted = [e for e in examples if e.origin == "corpus"]
    authored = [e for e in examples if e.origin == "authored"]
    assert len(quoted) == 2 and len(authored) == 3
    assert all(e.source["provenance"] == "quoted" and e.context for e in quoted)
    assert all(e.source is None and e.sentence_id is None for e in authored)
    assert {e.construction for e in examples} == {
        "universal",
        "existential",
        "negative_universal",
        "conditional",
        "obligation",
    }


@pytest.mark.parametrize("change", ["edited_quote", "fake_provenance", "duplicate_id"])
def test_reference_source_changes_and_false_quote_attribution_are_rejected(
    tmp_path, monkeypatch, change
):
    book = json.loads((PROJECT_ROOT / "data/fol/examples.json").read_text())
    if change == "edited_quote":
        book["examples"][3]["text"] = "ნივთი ნაკლიანია."
    elif change == "fake_provenance":
        book["examples"][0]["origin"] = "corpus"
        book["examples"][0]["sentence_id"] = "L11"
    else:
        book["examples"][1]["id"] = book["examples"][0]["id"]
    path = tmp_path / "data/fol/examples.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(book))
    corpus = load_corpus(PROJECT_ROOT / "data/corpus/annotated.json")
    monkeypatch.setattr("ufleba_lens.fol.examples.load_corpus", lambda path: corpus)
    with pytest.raises(ValueError):
        load_examples(tmp_path)
