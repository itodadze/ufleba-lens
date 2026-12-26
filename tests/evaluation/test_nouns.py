"""Keep development recall separate from lemma-held-out source checks."""

import json

import pytest

from tests.factories import noun_entry as entry
from tests.factories import prepare_noun_sources as prepare
from tests.factories import tagged_form as form
from ufleba_lens.evaluation.nouns import evaluate_nouns
from ufleba_lens.morphology.nouns.lexicon import build_noun_lexicon


def test_evaluation_withholds_test_lemma_from_training(tmp_path):
    inputs = prepare(
        tmp_path,
        [
            entry(
                "წიგნი",
                [
                    form("წიგნის", "genitive", "singular"),
                    form("წიგნები", "nominative", "plural"),
                ],
            )
        ],
    )
    expanded = tmp_path / "expanded"
    build_noun_lexicon(*inputs, expanded)
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "sentences": [
                    {
                        "id": "T1",
                        "tokens": [
                            {
                                "id": 1,
                                "form": "წიგნის",
                                "components": [
                                    {
                                        "form": "წიგნის",
                                        "lemma": "წიგნი",
                                        "part_of_speech": "noun",
                                        "features": {
                                            "case": "genitive",
                                            "number": "singular",
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report = evaluate_nouns(
        expanded / "nouns.csv", corpus, expanded / "proposals.jsonl.gz", sample_size=1
    )
    assert report["corpus_development_check"]["covered_lemmas"] == 1
    assert report["corpus_development_check"]["gold_reading_found"] == 1
    held_out = report["resource_held_out_check"]
    assert held_out["held_out_lemmas"] == 1
    assert held_out["training_entries"] == held_out["training_held_out_overlap"] == 0
    assert held_out["correct_genitives"] == 1


def test_invalid_holdout_size_fails_before_reading_files(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        evaluate_nouns(tmp_path, tmp_path, tmp_path, sample_size=0)
