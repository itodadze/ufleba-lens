"""Detection/correction metrics on authored diagnostic pairs and clean controls.

The runtime never loads these correction pairs. These are development diagnostics,
not independently annotated real-world errors. Sentence overlap with n-gram
training text is reported, and linked checks receive explicitly supplied syntax.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.spelling.models import (
    ClauseLink,
    ModifierLink,
    apply_edits,
    preview_corrections,
)
from ufleba_lens.spelling.rules import RULES
from ufleba_lens.text import normalize, tokenize


def _text_key(text):
    return tuple(normalize(t.form) for t in tokenize(text))


def evaluate_cases(checker, cases, *, training_texts=()):
    training = {_text_key(text) for text in training_texts}
    counts, by_category, errors, overlap = Counter(), defaultdict(Counter), [], []
    rows, abstentions = [], Counter()
    exercised_rules = set()
    for case in cases:
        text = case["text"]
        gold = {(e["start"], e["end"]): e for e in case["edits"]}
        if (
            len(gold) != len(case["edits"])
            or apply_edits(
                text,
                [
                    (e["start"], e["end"], e["original"], e["replacement"])
                    for e in case["edits"]
                ],
            )
            != case["corrected"]
        ):
            raise ValueError("Gold edits must uniquely reproduce the corrected text")
        if _text_key(text) in training or _text_key(case["corrected"]) in training:
            overlap.append(case["id"])
        for (start, end), edit in gold.items():
            if text[start:end] != edit["original"]:
                raise ValueError("Gold edit does not match original text")
        result = checker.check(
            text,
            clause_links=[ClauseLink(**r) for r in case.get("clause_links", [])],
            modifier_links=[ModifierLink(**r) for r in case.get("modifier_links", [])],
        )
        issues = defaultdict(list)
        for issue in result.issues:
            if issue.kind == "grammar":
                exercised_rules.add(issue.rule_id)
                exercised_rules.update(issue.related_rules)
            if issue.kind in {"spelling", "grammar"}:
                issues[(issue.start, issue.end)].append(issue)
            else:
                counts["unresolved_unknown_words"] += 1
        predicted = set(issues)
        proposals = [
            (start, end, group[0].original, group[0].suggestions[0].replacement)
            for (start, end), group in sorted(issues.items())
            if group[0].suggestions
        ]
        preview_error = None
        try:
            preview = preview_corrections(result, proposals)
        except ValueError as error:
            preview, preview_error = None, str(error)
        abstentions.update(d.code for d in result.diagnostics)
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "text": text,
                "expected": case["corrected"],
                "top1_preview": preview,
                "exact_correction": preview == case["corrected"],
                "preview_error": preview_error,
                "issues": [i.to_dict() for i in result.issues],
                "abstentions": [asdict(d) for d in result.diagnostics],
            }
        )
        tallies = {
            "cases": 1,
            "gold_edits": len(gold),
            "true_positives": len(predicted & gold.keys()),
            "false_positives": len(predicted - gold.keys()),
            "false_negatives": len(gold.keys() - predicted),
            "clean_controls": int(not gold),
            "clean_controls_with_false_alarm": int(not gold and bool(predicted)),
        }
        for span, edit in gold.items():
            # Preserve each checker's actual proposal ordering; do not rescore
            # distance-first spelling proposals by the secondary context score.
            ranked = [s for issue in issues[span] for s in issue.suggestions]
            alternatives = list(dict.fromkeys(s.replacement for s in ranked))
            tallies["correction_top1"] = tallies.get("correction_top1", 0) + int(
                bool(alternatives) and alternatives[0] == edit["replacement"]
            )
            tallies["correction_top3"] = tallies.get("correction_top3", 0) + int(
                edit["replacement"] in alternatives[:3]
            )
            if not alternatives or alternatives[0] != edit["replacement"]:
                errors.append(
                    {
                        "id": case["id"],
                        "original": edit["original"],
                        "expected": edit["replacement"],
                        "suggestions": alternatives[:5],
                    }
                )
        for span in predicted - gold.keys():
            errors.append(
                {
                    "id": case["id"],
                    "false_alarm": [issue.to_dict() for issue in issues[span]],
                }
            )
        counts.update(tallies)
        by_category[case["category"]].update(tallies)
    precision = counts["true_positives"] / max(
        1, counts["true_positives"] + counts["false_positives"]
    )
    recall = counts["true_positives"] / max(1, counts["gold_edits"])
    return {
        **counts,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall
        else 0,
        "correction_top1_rate": round(
            counts["correction_top1"] / max(1, counts["gold_edits"]), 4
        ),
        "correction_top3_rate": round(
            counts["correction_top3"] / max(1, counts["gold_edits"]), 4
        ),
        "training_sentence_overlap_ids": overlap,
        "grammar_rules_exercised": sorted(exercised_rules),
        "exact_sentence_corrections": sum(r["exact_correction"] for r in rows),
        "incompatible_top1_selections": sum(
            r["preview_error"] is not None for r in rows
        ),
        "cases_with_abstentions": sum(bool(r["abstentions"]) for r in rows),
        "abstention_reasons": dict(abstentions),
        "by_category": dict(by_category),
        "errors": errors,
        "case_details": rows,
        "note": "Authored development diagnostics, not independent expert gold or general-domain accuracy. Unknown words without proposals are counted separately. Supplied syntax links are honored; automatic roles require unique grammatical evidence. Original gold edits are retained even where removing noun-role shortcuts reduces automatic coverage.",
    }


def evaluate_project(root, *, checker=None):
    root = Path(root)
    checker = checker or SpellChecker.from_project(root)
    case_file = root / "data/spelling/cases.json"
    book = json.loads(case_file.read_text(encoding="utf-8"))
    corpus = json.loads((root / CORPUS_PATH).read_text(encoding="utf-8"))
    report = evaluate_cases(
        checker, book["cases"], training_texts=[s["text"] for s in corpus["sentences"]]
    )
    return {
        "schema_version": "1.0",
        "diagnostics": report,
        "model": checker.metadata,
        "case_file_sha256": hashlib.sha256(case_file.read_bytes()).hexdigest(),
        "rule_catalog": [asdict(rule) for rule in RULES],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_project(args.root)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in report["diagnostics"].items()
                if k not in {"errors", "by_category"}
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
