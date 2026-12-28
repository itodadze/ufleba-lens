"""Prospective QA round: separate development, validation and older regressions."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ufleba_lens.evaluation.protocol import (
    environment,
    input_fingerprints,
    sha256,
    text_key,
)
from ufleba_lens.evaluation.qa import evaluate, load_checks
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages

BASELINE = "data/evaluation/qa_paraphrase_baseline_evaluation.json"


def load_round(root, passage_ids):
    root = Path(root)
    protocol = json.loads(
        (root / "data/qa/paraphrase_protocol.json").read_text(encoding="utf-8")
    )
    if protocol.get("schema_version") != "1.0" or set(
        protocol.get("references", {})
    ) != {"data/qa/paraphrases.json", "data/qa/paraphrase_validation.json"}:
        raise ValueError("Expected complete version 1.0 QA paraphrase protocol")
    if any(sha256(root / p) != h for p, h in protocol["references"].items()):
        raise ValueError("Frozen QA paraphrase references changed")
    if (
        sha256(root / "data/evaluation/results.json")
        != protocol["phase5_baseline_sha256"]
    ):
        raise ValueError("The original Phase 5 baseline must remain unchanged")
    books = {
        name: load_checks(root / path, passage_ids)
        for name, path in (
            ("development", "data/qa/paraphrases.json"),
            ("validation", "data/qa/paraphrase_validation.json"),
        )
    }
    known = {
        text_key(c["text"])
        for section in ("questions", "statements")
        for c in books["development"][section]
    }
    for path in ("data/qa/checks.json", "data/evaluation/checks.json"):
        old = json.loads((root / path).read_text(encoding="utf-8"))
        old = old.get("qa", old)
        known.update(
            text_key(c["text"])
            for section in ("questions", "statements")
            for c in old[section]
        )
    if any(
        text_key(c["text"]) in known
        for section in ("questions", "statements")
        for c in books["validation"][section]
    ):
        raise ValueError("Validation inputs overlap existing QA development checks")
    return protocol, books


def run(root, answerers, *, baseline=False):
    root = Path(root).resolve()
    ids = {p.id for p in next(iter(answerers.values())).retriever.passages}
    protocol, books = load_round(root, ids)
    inputs = input_fingerprints(root)
    if baseline and any(
        sha256(root / p) != h for p, h in protocol["baseline_implementation"].items()
    ):
        raise ValueError(
            "Cannot replace baseline predictions with a changed QA implementation"
        )
    old = json.loads(
        (root / "data/evaluation/checks.json").read_text(encoding="utf-8")
    )["qa"]
    reports = {
        name: {
            **{
                split: evaluate(root, answerer, checks=book)
                for split, book in books.items()
            },
            "phase5_regression": evaluate(root, answerer, checks=old),
            "original_development": evaluate(root, answerer),
        }
        for name, answerer in answerers.items()
    }
    if input_fingerprints(root) != inputs:
        raise ValueError("Source or data changed during the QA evaluation")
    result = {
        "schema_version": "1.0",
        "stage": "baseline" if baseline else "candidate_validation",
        "generated_at": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "environment": environment(),
        "inputs": inputs,
        "reports": reports,
        "limits": "Same known domain and authored paraphrases; not independent expert or source-held-out accuracy. Baseline validation predictions were saved before development and withheld from tuning. The candidate source snapshot was fixed before inspecting validation outputs; later runs are regressions.",
    }
    if not baseline:
        prior_path = root / BASELINE
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if prior.get("stage") != "baseline" or prior.get("protocol") != protocol:
            raise ValueError("Candidate and baseline need identical frozen references")
        result["baseline_report_sha256"] = sha256(prior_path)
        result["baseline_metrics"] = {
            mode: {split: r["metrics"] for split, r in groups.items()}
            for mode, groups in prior["reports"].items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--with-vectors", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output == root / "data/evaluation/results.json":
        raise ValueError("Preserve the original Phase 5 baseline report")
    if args.baseline and (output != root / BASELINE or output.exists()):
        raise ValueError("Baseline output must be the unused fixed baseline path")
    if not args.baseline and output == root / BASELINE:
        raise ValueError("Candidate results cannot overwrite baseline predictions")
    passages = load_passages(
        root / "data/retrieval/passages.json", corpus_path=root / CORPUS_PATH
    )
    answerers = {"surface": Answerer(BM25Index(passages))}
    if args.with_vectors:
        from ufleba_lens.evaluation.qa import build_answerer

        answerers["deployed_hybrid"] = build_answerer(root, with_vectors=True)
    report = run(root, answerers, baseline=args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    pending.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pending.replace(args.output)
    # During development show only development results; never expose validation.
    print(
        json.dumps(
            {
                mode: {
                    split: r["metrics"]
                    for split, r in groups.items()
                    if not args.baseline or split == "development"
                }
                for mode, groups in report["reports"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
