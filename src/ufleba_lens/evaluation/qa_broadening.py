"""Evidence-based QA breadth: frozen development, validation and old regressions."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ufleba_lens.evaluation import qa
from ufleba_lens.evaluation.protocol import environment, input_fingerprints, sha256
from ufleba_lens.qa.engine import Answerer

BASELINE = "data/evaluation/qa_broadening_baseline_evaluation.json"


def load_round(root, passage_ids):
    root = Path(root)
    protocol = json.loads((root / "data/qa/broad_protocol.json").read_text())
    if protocol.get("schema_version") != "1.0":
        raise ValueError("Expected version 1.0 broad QA protocol")
    for name, digest in {
        **protocol["references"],
        **protocol["protected_reports"],
    }.items():
        if sha256(root / name) != digest:
            raise ValueError("Frozen QA references or historical reports changed")
    books = {}
    known = set()
    for split in ("development", "validation"):
        book = json.loads((root / f"data/qa/broad_{split}.json").read_text())
        ids = set()
        for case in book["questions"]:
            required, allowed = (
                set(case["required_passage_ids"]),
                set(case["allowed_passage_ids"]),
            )
            if (
                case["id"] in ids
                or not case["text"].strip()
                or case["kind"] not in {"fact", "extractive", "abstain"}
                or not required <= allowed <= passage_ids
            ):
                raise ValueError("Invalid broad QA reference")
            if case["kind"] == "abstain" and allowed:
                raise ValueError("Abstention references cannot supply answers")
            ids.add(case["id"])
            if case["text"] in known:
                raise ValueError("QA inputs must be distinct across splits")
            known.add(case["text"])
        books[split] = book
    return protocol, books


def evaluate(answerer, cases):
    rows = []
    for case in cases:
        result = answerer.answer(case["text"])
        evidence = [e for p in result["parts"] for e in p["evidence"]]
        found = set(result["evidence_passage_ids"])
        facts = {
            p["relation"]: p["value"]
            for p in result["parts"]
            if p["status"] == "resolved" and p["relation"] is not None
        }
        exact = all(
            e["quote"] == e["passage"]["text"][e["start"] : e["end"]] for e in evidence
        )
        coverage = set(case["required_passage_ids"]) <= found
        precision = found <= set(case["allowed_passage_ids"])
        if case["kind"] == "abstain":
            matched = (
                result["status"] in {"unsupported", "insufficient_evidence"}
                and not evidence
            )
        else:
            matched = (
                result["status"] == "answered" and coverage and precision and exact
            )
            if case["kind"] == "fact":
                matched = matched and facts == case["facts"]
        rows.append(
            {
                **case,
                "matched": matched,
                "actual_status": result["status"],
                "actual_facts": facts,
                "actual_passage_ids": sorted(found),
                "exact_quotes": exact,
                "cited_quotes": len(evidence),
                "exact_cited_quotes": sum(
                    e["quote"] == e["passage"]["text"][e["start"] : e["end"]]
                    for e in evidence
                ),
                "result": result,
            }
        )
    groups = {}
    for kind in ("fact", "extractive", "abstain"):
        subset = [r for r in rows if r["kind"] == kind]
        groups[kind] = {
            "matched": sum(r["matched"] for r in subset),
            "total": len(subset),
        }
    return {
        "metrics": {
            "matched": sum(r["matched"] for r in rows),
            "total": len(rows),
            "by_kind": groups,
            "cited_quotes": sum(r["cited_quotes"] for r in rows),
            "exact_cited_quotes": sum(r["exact_cited_quotes"] for r in rows),
        },
        "questions": rows,
    }


def regressions(root, answerer):
    root = Path(root)
    books = {
        "original": None,
        "paraphrases": "data/qa/paraphrases.json",
        "paraphrase_validation": "data/qa/paraphrase_validation.json",
    }
    result = {
        name: qa.evaluate(
            root,
            answerer,
            checks=json.loads((root / path).read_text()) if path else None,
        )
        for name, path in books.items()
    }
    book = json.loads((root / "data/evaluation/checks.json").read_text())
    result["phase5"] = qa.evaluate(root, answerer, checks=book["qa"])
    book = json.loads((root / "data/evaluation/reliability_checks.json").read_text())
    for split in ("development", "validation"):
        result["reliability_" + split] = qa.evaluate(
            root, answerer, checks=book["qa"][split]
        )
    return result


def run(root, indexes, *, baseline=False, development_only=False):
    root = Path(root).resolve()
    protocol, books = load_round(
        root, {p.id for p in next(iter(indexes.values())).passages}
    )
    inputs = input_fingerprints(root)
    if baseline and any(
        sha256(root / p) != h for p, h in protocol["baseline_sources"].items()
    ):
        raise ValueError("Baseline implementation changed")
    reports = {}
    for name, index in indexes.items():
        answerer = Answerer(index)
        reports[name] = {
            s: evaluate(answerer, b["questions"])
            for s, b in books.items()
            if not development_only or s == "development"
        }
        reports[name]["regressions"] = regressions(root, answerer)
    if input_fingerprints(root) != inputs:
        raise ValueError("Source/data changed during broad QA evaluation")
    result = {
        "schema_version": "1.0",
        "stage": "baseline"
        if baseline
        else "development_probe"
        if development_only
        else "candidate_validation",
        "generated_at": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "environment": environment(),
        "inputs": inputs,
        "reports": reports,
        "limits": protocol["limits"]
        + " Exact quotes measure fidelity; required/allowed source labels measure scoped evidence selection, not semantic completeness. Structured fact answers and extractive source responses are reported separately.",
    }
    if not baseline and not development_only:
        prior = json.loads((root / BASELINE).read_text())
        if prior["protocol"] != protocol or prior["stage"] != "baseline":
            raise ValueError("Candidate and baseline need identical frozen references")
        result["baseline_report_sha256"] = sha256(root / BASELINE)
        result["baseline_metrics"] = {
            name: {
                split: r["metrics"]
                for split, r in sets.items()
                if split != "regressions"
            }
            for name, sets in prior["reports"].items()
        }
    return result


def save(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-vectors", action="store_true")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output.is_relative_to(root / "data"):
        raise ValueError("Preserve historical reports; write reruns in .cache")
    answerer = qa.build_answerer(root, with_vectors=args.with_vectors)
    report = run(
        root,
        {"deployed" if args.with_vectors else "surface": answerer.retriever},
        development_only=args.development_only,
    )
    save(report, output)
    print(
        json.dumps(
            {
                name: {
                    split: r["metrics"]
                    for split, r in sets.items()
                    if split != "regressions"
                }
                for name, sets in report["reports"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
