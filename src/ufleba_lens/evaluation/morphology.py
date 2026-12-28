"""Candidate recall on development text and source-held-out verb checks.

The corpus informed lexical review and is NOT held-out accuracy. These metrics
ask whether a gold reading occurs among candidates, not whether it ranks first.
Separate source checks withhold subject cells or citation-to-masdar links before
fitting. Dictionary agreement is useful validation, not independent expert gold.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.morphology.verbs.fst import (
    fit_rules,
    rule_forms,
)
from ufleba_lens.morphology.verbs.mappings import MasdarMapper
from ufleba_lens.morphology.verbs.patterns import VerbPatternModel
from ufleba_lens.paths import CORPUS_PATH


def _candidates(analyses):
    """View bound components with their own features, not their host's POS."""
    for analysis in analyses:
        yield analysis.lemma, analysis.part_of_speech, dict(analysis.features)
        for component in analysis.components:
            if component.part_of_speech == "adposition":
                yield component.lemma, "adposition", {}
            elif component.part_of_speech == "auxiliary_verb":
                yield (
                    component.lemma,
                    "auxiliary_verb",
                    {
                        "verb_form": "finite",
                        "person": analysis.feature("copula_person"),
                        "number": analysis.feature("copula_number"),
                        "screeve": analysis.feature("copula_screeve"),
                    },
                )


def evaluate_corpus(analyzer, sentences):
    totals, by_pos, misses = Counter(), defaultdict(Counter), []
    decomposition_counts = Counter()
    for sentence in sentences:
        for token in sentence["tokens"]:
            analyses = analyzer.analyze_word(token["form"])
            candidates = list(_candidates(analyses))
            statuses = {a.decomposition_status for a in analyses}
            status = (
                "complete"
                if "complete" in statuses
                else "partial"
                if "partial" in statuses
                else "unavailable"
                if "unavailable" in statuses
                else "not_applicable"
                if analyses
                else "unrecognized"
            )
            decomposition_counts[status] += 1
            totals["tokens"] += 1
            totals["tokens_with_candidates"] += bool(analyses)
            for component in token["components"]:
                lemma, pos = component["lemma"], component["part_of_speech"]
                matches = [
                    features
                    for candidate_lemma, candidate_pos, features in candidates
                    if (candidate_lemma, candidate_pos) == (lemma, pos)
                ]
                exact = any(
                    all(features.get(k) == v for k, v in component["features"].items())
                    for features in matches
                )
                for counts in (totals, by_pos[pos]):
                    counts["components"] += 1
                    counts["lemma_and_pos_found"] += bool(matches)
                    counts["all_annotated_features_found"] += exact
                if not exact:
                    misses.append(
                        {
                            "sentence_id": sentence["id"],
                            "token_id": token["id"],
                            "form": token["form"],
                            "component": component["form"],
                            "lemma": lemma,
                            "part_of_speech": pos,
                            "features": component["features"],
                            "reason": "missing_features"
                            if matches
                            else "missing_lemma_or_pos",
                        }
                    )
    return {
        **totals,
        "by_part_of_speech": dict(by_pos),
        "misses": misses,
        "decomposition_availability": dict(decomposition_counts),
        "decomposition_note": "Per token, the best available candidate explanation is counted once. Availability is not independently annotated segmentation accuracy.",
        "note": "Development candidate recall, including bound components; not disambiguation accuracy. Missing features count as misses, not correct predictions.",
    }


def _hash_key(value):
    return hashlib.sha256(str(value).encode()).digest()


def evaluate_verb_rules(forms, sample_size=300):
    """Withhold 3PL; fit the remaining five cells of complete source paradigms."""
    groups = defaultdict(lambda: defaultdict(list))
    for item in forms:
        a, f = item.analysis, item.analysis.features
        if (
            a.evidence not in {"source_supported", "source_warning"}
            or f.inverted
            or f.mood
        ):
            continue
        key = (
            a.lemma,
            a.source_citation,
            a.lemma_convention,
            f.screeve,
            f.object_person,
            f.object_number,
            f.object_role,
        )
        if f.person is not None and f.number is not None:
            groups[key][(f.person, f.number)].append(item)
    eligible = {
        key: cells
        for key, cells in groups.items()
        if len(cells) == 6
        and all(len({x.form for x in values}) == 1 for values in cells.values())
    }
    held_out = sorted(eligible, key=_hash_key)[:sample_size]
    held_out_citations = {key[1] for key in held_out}
    model_training = [
        item
        for item in forms
        if item.analysis.source_citation not in held_out_citations
    ]
    model = VerbPatternModel.from_forms(model_training)
    counts, errors = Counter(), []
    for key in held_out:
        cells = eligible[key]
        gold = {item.form for item in cells[(3, "plural")]}
        training = [
            values[0] for cell, values in cells.items() if cell != (3, "plural")
        ]
        predictions = {
            item.form
            for rule in model.select(fit_rules(training))
            for item in rule_forms(rule)
            if (item.analysis.features.person, item.analysis.features.number)
            == (3, "plural")
        }
        counts["paradigms"] += 1
        counts["training_held_out_cell_overlap"] += any(
            (x.analysis.features.person, x.analysis.features.number) == (3, "plural")
            for x in training
        )
        if not predictions:
            counts["abstained"] += 1
        elif predictions == gold:
            counts["exact_predictions"] += 1
        elif predictions & gold:
            counts["includes_gold_with_extra_candidates"] += 1
        else:
            counts["incorrect_predictions"] += 1
        if predictions and predictions != gold:
            errors.append(
                {
                    "lemma": key[0],
                    "source_citation": key[1],
                    "screeve": key[3],
                    "predicted": sorted(predictions),
                    "source_forms": sorted(gold),
                }
            )
    return {
        **{
            k: counts[k]
            for k in (
                "paradigms",
                "exact_predictions",
                "includes_gold_with_extra_candidates",
                "incorrect_predictions",
                "abstained",
                "training_held_out_cell_overlap",
            )
        },
        "errors": errors,
        "pattern_model_held_out_citation_overlap": len(
            {item.analysis.source_citation for item in model_training}
            & held_out_citations
        ),
        "note": "3PL withheld before fitting; screeve/stem-tail preferences train on other complete source paradigms, excluding all held-out citations. Not sentence-level accuracy or an expert gold test.",
    }


def evaluate_masdar_mappings(mapping_rows, sample_size=300):
    pairs = [
        (row["source_citation"], row["masdars"])
        for row in mapping_rows
        if row["status"] in {"source_supported", "reviewed"}
        and "|" not in row["masdars"]
        and row["masdars"]
    ]
    held_out = set(sorted({c for c, _ in pairs}, key=_hash_key)[:sample_size])
    training = [(c, target) for c, target in pairs if c not in held_out]
    # Noun attestation is available, but held-out citation->noun links are not.
    model = MasdarMapper(training, {target for _, target in pairs})
    counts, errors = Counter(), []
    for citation, gold in pairs:
        if citation not in held_out:
            continue
        target, _ = model.predict(citation)
        counts["citations"] += 1
        counts[
            "abstained"
            if target is None
            else "correct"
            if target == gold
            else "incorrect"
        ] += 1
        if target is not None and target != gold:
            errors.append(
                {
                    "source_citation": citation,
                    "predicted": target,
                    "source_masdar": gold,
                }
            )
    return {
        **{k: counts[k] for k in ("citations", "correct", "incorrect", "abstained")},
        "training_held_out_citation_overlap": len({c for c, _ in training} & held_out),
        "errors": errors,
        "note": "Deterministic citation holdout using source/review links only; inferred links are excluded from reference data. Agreement with sources is not expert-verified correctness.",
    }


def evaluate_sources(analyzer, lexical_file):
    """Optional exhaustive path check; source conformance is not NLP accuracy."""
    expected = defaultdict(set)
    for item in analyzer.verbs.forms:
        expected[item.form].add(item.analysis)
    for rule in analyzer.verbs.rules:
        for item in rule_forms(rule):
            expected[item.form].add(item.analysis)
    verb_misses = []
    for word, readings in expected.items():
        for reading in readings - set(analyzer.verbs.analyze(word)):
            verb_misses.append(
                {
                    "form": word,
                    "lemma": reading.lemma,
                    "features": str(reading.features),
                }
            )
    lexical = defaultdict(set)
    with gzip.open(lexical_file, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            lexical[row["form"]].add(
                MorphAnalysis.create(
                    row["lemma"], row["part_of_speech"], row["features"]
                )
            )
    lexical_misses = []
    for word, readings in lexical.items():
        for reading in readings - set(analyzer.lexical.analyze(word)):
            lexical_misses.append({"form": word, **reading.to_dict()})
    generation_count, generation_misses = 0, []
    for rule in analyzer.verbs.rules:
        for item in rule_forms(rule):
            a, f = item.analysis, item.analysis.features
            outputs = analyzer.verbs.generate(
                a.lemma,
                screeve=f.screeve,
                person=f.person,
                number=f.number,
                object_person=f.object_person,
                object_number=f.object_number,
                source_citation=a.source_citation,
                include_source_variants=True,
            )
            generation_count += 1
            if item.form not in outputs:
                generation_misses.append(
                    {"form": item.form, "lemma": a.lemma, "features": str(f)}
                )
    return {
        "verb_readings_checked": sum(map(len, expected.values())),
        "missing_verb_readings": verb_misses,
        "lexical_source_readings_checked": sum(map(len, lexical.values())),
        "missing_lexical_source_readings": lexical_misses,
        "verb_rule_generation_cells_checked": generation_count,
        "missing_verb_rule_generation_cells": generation_misses,
        "note": "Network/source conformance and round trips validate implementation, not linguistic correctness of every source annotation.",
    }


def evaluate_project(root, analyzer=None, *, check_sources=False):
    root = Path(root)
    analyzer = analyzer or MorphologyAnalyzer.from_project(root)
    corpus = json.loads((root / CORPUS_PATH).read_text(encoding="utf-8"))
    verbs = root / "data/fst/verbs/expanded"
    with (verbs / "mappings.csv").open(encoding="utf-8", newline="") as stream:
        mappings = list(csv.DictReader(stream))
    report = {
        "schema_version": "1.0",
        "corpus_development_check": evaluate_corpus(analyzer, corpus["sentences"]),
        "verb_rule_held_out_check": evaluate_verb_rules(analyzer.verbs.forms),
        "masdar_mapping_held_out_check": evaluate_masdar_mappings(mappings),
        "inventory": {
            "verb": json.loads((verbs / "source.json").read_text()),
            "lexical": json.loads((root / "data/fst/lexical/source.json").read_text()),
        },
    }
    if check_sources:
        report["source_conformance_check"] = evaluate_sources(
            analyzer, root / "data/fst/lexical/forms.jsonl.gz"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--check-sources",
        action="store_true",
        help="Exhaustively check lexical and verb-rule paths; takes several minutes.",
    )
    args = parser.parse_args()
    report = evaluate_project(args.root, check_sources=args.check_sources)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: {k: v for k, v in value.items() if k not in {"misses", "errors"}}
                for key, value in report.items()
                if key.endswith("check")
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if any(
        value
        for key, value in report.get("source_conformance_check", {}).items()
        if key.startswith("missing_")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
