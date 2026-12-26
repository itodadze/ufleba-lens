"""Keep candidate recall honest and prevent held-out feature leakage."""

import gzip
import json
from types import SimpleNamespace

from ufleba_lens.evaluation.morphology import (
    evaluate_corpus,
    evaluate_masdar_mappings,
    evaluate_sources,
    evaluate_verb_rules,
)
from ufleba_lens.morphology.lexical import LexicalFST
from ufleba_lens.morphology.models import MorphAnalysis, SurfaceComponent
from ufleba_lens.morphology.verbs.fst import VerbFST, VerbRule, rule_forms


def test_missing_features_are_not_counted_as_correct():
    class Analyzer:
        def analyze_word(self, word):
            return (MorphAnalysis.create("ნივთი", "noun"),)

    report = evaluate_corpus(
        Analyzer(),
        [
            {
                "id": "X",
                "tokens": [
                    {
                        "id": 1,
                        "form": "ნივთს",
                        "components": [
                            {
                                "form": "ნივთს",
                                "lemma": "ნივთი",
                                "part_of_speech": "noun",
                                "features": {"case": "dative"},
                            }
                        ],
                    }
                ],
            }
        ],
    )
    assert report["lemma_and_pos_found"] == 1
    assert report["all_annotated_features_found"] == 0
    assert report["misses"][0]["reason"] == "missing_features"


def test_bound_components_are_evaluated_with_their_own_grammatical_features():
    class Analyzer:
        def analyze_word(self, word):
            return (
                MorphAnalysis.create(
                    "ნივთი",
                    "noun",
                    {
                        "case": "dative",
                        "postposition": "ში",
                        "copula_person": 3,
                        "copula_number": "singular",
                        "copula_screeve": "present",
                    },
                    components=(
                        SurfaceComponent("ნივთ", "ნივთი", "noun"),
                        SurfaceComponent("ში", "ში", "adposition"),
                        SurfaceComponent("ა", "ყოფნა", "auxiliary_verb"),
                    ),
                ),
            )

    report = evaluate_corpus(
        Analyzer(),
        [
            {
                "id": "X",
                "tokens": [
                    {
                        "id": 1,
                        "form": "ნივთშია",
                        "components": [
                            {
                                "form": "ნივთ",
                                "lemma": "ნივთი",
                                "part_of_speech": "noun",
                                "features": {"case": "dative"},
                            },
                            {
                                "form": "ში",
                                "lemma": "ში",
                                "part_of_speech": "adposition",
                                "features": {},
                            },
                            {
                                "form": "ა",
                                "lemma": "ყოფნა",
                                "part_of_speech": "auxiliary_verb",
                                "features": {"person": 3},
                            },
                        ],
                    }
                ],
            }
        ],
    )
    assert report["all_annotated_features_found"] == 3


def test_source_rule_holdout_withholds_the_cell_before_fitting():
    forms = rule_forms(
        VerbRule(
            "მიღება",
            "მიიღებს",
            "aorist",
            "მი",
            "იღ",
            "v_e_o_es",
            evidence="source_supported",
        )
    )
    report = evaluate_verb_rules(forms)
    assert report["paradigms"] == 1
    assert report["training_held_out_cell_overlap"] == 0
    assert report["exact_predictions"] == 1


def test_inferred_masdar_links_never_become_reference_gold():
    report = evaluate_masdar_mappings(
        [
            {
                "source_citation": "მიიღებს",
                "masdars": "მიღება",
                "status": "rule_inferred",
            },
            {
                "source_citation": "აიღებს",
                "masdars": "აღება",
                "status": "source_supported",
            },
        ]
    )
    assert report["citations"] == 1
    assert report["training_held_out_citation_overlap"] == 0
    assert report["abstained"] == 1


def test_exhaustive_source_check_validates_both_directions(tmp_path):
    rule = VerbRule("მიღება", "მიიღებს", "aorist", "მი", "იღ", "v_e_o_es")
    a = MorphAnalysis.create("მე", "pronoun", {"person": 1})
    analyzer = SimpleNamespace(
        verbs=VerbFST(rules=[rule]), lexical=LexicalFST([("მე", a)])
    )
    path = tmp_path / "forms.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps({"form": "მე", **a.to_dict()}, ensure_ascii=False) + "\n"
        )
    report = evaluate_sources(analyzer, path)
    assert report["verb_readings_checked"] == 6
    assert report["verb_rule_generation_cells_checked"] == 6
    assert report["lexical_source_readings_checked"] == 1
    assert all(not value for key, value in report.items() if key.startswith("missing_"))


def test_source_check_reports_unreachable_paths_instead_of_silent_success(tmp_path):
    rule = VerbRule("მიღება", "მიიღებს", "aorist", "მი", "იღ", "v_e_o_es")
    path = tmp_path / "forms.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "form": "მე",
                    "lemma": "მე",
                    "part_of_speech": "pronoun",
                    "features": {},
                }
            )
            + "\n"
        )
    analyzer = SimpleNamespace(
        verbs=SimpleNamespace(
            forms=(),
            rules=(rule,),
            analyze=lambda word: (),
            generate=lambda *args, **kwargs: (),
        ),
        lexical=SimpleNamespace(analyze=lambda word: ()),
    )
    report = evaluate_sources(analyzer, path)
    assert len(report["missing_verb_readings"]) == 6
    assert len(report["missing_verb_rule_generation_cells"]) == 6
    assert len(report["missing_lexical_source_readings"]) == 1
