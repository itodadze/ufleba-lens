"""BLEU/chrF, explicit meaning slots and coverage for controlled text transfer.

Metric implementation: https://github.com/mjpost/sacrebleu
The references are small authored development checks, not general MT accuracy.
Empty outputs remain in metric denominators; rejection checks are separate.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

from ufleba_lens.corpus import load_corpus
from ufleba_lens.translation.engine import parse, translate
from ufleba_lens.translation.models import Unsupported
from ufleba_lens.translation.references import load_checks, slot_matches


def overlap_scores(hypotheses, references):
    if not hypotheses or len(hypotheses) != len(references):
        raise ValueError(
            "Metrics require equally sized nonempty hypothesis/reference lists"
        )
    bleu, chrf = BLEU(tokenize="13a"), CHRF(char_order=6, word_order=0, beta=2)
    a = bleu.corpus_score(hypotheses, [references])
    b = chrf.corpus_score(hypotheses, [references])
    return {
        "bleu": round(a.score, 4),
        "chrf": round(b.score, 4),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }


def _direction(cases, source, target):
    rows, hypotheses, references = [], [], []
    for case in cases:
        result = translate(case[source], source, target)
        reference = None
        try:
            reference = parse(case[target], target)
        except Unsupported:
            pass
        rows.append(
            {
                "id": case["id"],
                "corpus_id": case["corpus_id"],
                "source": case[source],
                "reference": case[target],
                "status": result.status,
                "hypothesis": result.text,
                "reason": result.reason,
                "expected_slot_match": slot_matches(result.meaning, case["expected"]),
                "reference_meaning_match": result.meaning is not None
                and result.meaning == reference,
            }
        )
        hypotheses.append(result.text or "")
        references.append(case[target])
    return {
        "metrics": {
            "cases": len(rows),
            "translated": sum(r["status"] == "supported" for r in rows),
            "expected_slot_matches": sum(r["expected_slot_match"] for r in rows),
            "reference_meaning_matches": sum(
                r["reference_meaning_match"] for r in rows
            ),
            **overlap_scores(hypotheses, references),
        },
        "cases": rows,
    }


def evaluate(root):
    root = Path(root).resolve()
    book = load_checks(root)
    groups = {
        group: {
            f"{source}_to_{target}": _direction(book[group], source, target)
            for source, target in (("ka", "en"), ("en", "ka"))
        }
        for group in ("development", "generalization")
    }
    rejected = []
    for case in book["rejections"]:
        source = case["language"]
        result = translate(case["text"], source, "en" if source == "ka" else "ka")
        rejected.append(
            {
                **case,
                "actual_status": result.status,
                "translation": result.text,
                "matched": result.status == case["status"] and result.text is None,
            }
        )
    corpus = load_corpus(root / "data/annotation_trial.json")
    coverage = []
    for sentence in corpus["sentences"]:
        result = translate(sentence["text"])
        coverage.append({"id": sentence["id"], "status": result.status})
    paths = [
        root / "data/translation/checks.json",
        root / "data/annotation_trial.json",
        root / "pyproject.toml",
        root / "src/ufleba_lens/text.py",
        root / "src/ufleba_lens/corpus.py",
        root / "src/ufleba_lens/fol/grammar.py",
        Path(__file__),
    ]
    paths.extend((root / "src/ufleba_lens/translation").glob("*.py"))
    paths.extend((root / "src/ufleba_lens/morphology/nouns").glob("*.py"))
    return {
        "schema_version": "1.0",
        "note": book["note"],
        "method": "controlled_semantic_transfer_with_noun_fst",
        "metric_packages": {
            "sacrebleu": version("sacrebleu"),
            "pyfoma": version("pyfoma"),
        },
        "sets": groups,
        "rejections": {
            "cases": len(rejected),
            "matched": sum(r["matched"] for r in rejected),
            "details": rejected,
        },
        "corpus_coverage": {
            "note": "Coverage only: a complete parse and target-meaning check do not establish translation accuracy. The full 140-sentence corpus is outside this limited grammar's coverage target; unsupported items remain visible.",
            "total": len(coverage),
            "translated": sum(r["status"] == "supported" for r in coverage),
            "supported_ids": [r["id"] for r in coverage if r["status"] == "supported"],
            "cases": coverage,
        },
        "inputs": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.root)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                group: {direction: r["metrics"] for direction, r in directions.items()}
                for group, directions in report["sets"].items()
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "rejections": report["rejections"]["matched"],
                "corpus_coverage": report["corpus_coverage"]["supported_ids"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
