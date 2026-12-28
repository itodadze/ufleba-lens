"""Budget-aware summary coverage with frozen development/validation information units."""

import argparse
import json
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

from ufleba_lens.evaluation import summarization
from ufleba_lens.evaluation.protocol import (
    environment,
    input_fingerprints,
    sha256,
    text_key,
)
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.summarization.sentences import sentence_spans

BASELINE = "data/evaluation/summary_coverage_baseline_evaluation.json"


def load_round(root, passages):
    root = Path(root)
    protocol = json.loads(
        (root / "data/summarization/coverage_protocol.json").read_text(encoding="utf-8")
    )
    if protocol.get("schema_version") != "1.0" or set(
        protocol.get("references", {})
    ) != {"data/summarization/coverage_checks.json"}:
        raise ValueError("Expected complete summary coverage protocol")
    for path, digest in {
        **protocol["references"],
        **protocol["protected_reports"],
    }.items():
        if sha256(root / path) != digest:
            raise ValueError("Frozen summary references or protected reports changed")
    by_id = {p.id: p for p in passages}
    book = summarization.load_checks(
        root / "data/summarization/coverage_checks.json",
        set(by_id),
        allowed_splits=("development", "validation"),
    )
    for case in book["cases"]:
        units = case.get("required_units")
        if not isinstance(units, list) or not units:
            raise ValueError("Coverage cases need nonempty information units")
        seen = set()
        for unit in units:
            if (
                not isinstance(unit.get("id"), str)
                or not unit["id"]
                or unit["id"] in seen
                or not isinstance(unit.get("alternatives"), list)
                or not unit["alternatives"]
            ):
                raise ValueError(
                    "Information units need unique IDs and source alternatives"
                )
            seen.add(unit["id"])
            for anchor in unit["alternatives"]:
                if (
                    anchor.get("passage_id") not in case["passage_ids"]
                    or not isinstance(anchor.get("text"), str)
                    or not anchor["text"].strip()
                    or anchor["text"] not in by_id[anchor["passage_id"]].text
                ):
                    raise ValueError(
                        "Information unit must quote a supplied candidate passage"
                    )
    development = {
        text_key(c["query"]) for c in book["cases"] if c["split"] == "development"
    }
    if any(
        text_key(c["query"]) in development
        for c in book["cases"]
        if c["split"] == "validation"
    ):
        raise ValueError("Development and validation query families overlap exactly")
    return protocol, book


def _covered(unit, selected, hypothesis=None):
    return any(
        a["passage_id"] in selected and (hypothesis is None or a["text"] in hypothesis)
        for a in unit["alternatives"]
    )


def attainable_units(case, passages):
    """Small exhaustive budget bound, not a runtime selector or relevance oracle.

    Complete passage groups cost their unique sentence count. A single atomic
    passage may exceed the target, as in the original and candidate summarizers.
    """
    words = {
        p.id: {s.text for s in sentence_spans(p.text)}
        for p in passages
        if p.id in case["passage_ids"]
    }
    best = 0
    for length in range(1, len(words) + 1):
        for ids in combinations(words, length):
            cost = len(set.union(*(words[i] for i in ids)))
            if cost <= case["target_sentences"] or length == 1:
                best = max(
                    best, sum(_covered(u, set(ids)) for u in case["required_units"])
                )
    return best


def evaluate_cases(cases, passages, *, tokenizer=None):
    report = summarization.evaluate_cases(cases, passages, tokenizer=tokenizer)
    for row in report["cases"]:
        ids = set(row["selected_passage_ids"])
        row["covered_units"] = [
            u["id"]
            for u in row["required_units"]
            if _covered(u, ids, row["hypothesis"])
        ]
        row["missing_units"] = [
            u["id"]
            for u in row["required_units"]
            if u["id"] not in row["covered_units"]
        ]
        row["budget_attainable_units"] = attainable_units(row, passages)
    for split, metrics in report["sets"].items():
        rows = [r for r in report["cases"] if r["split"] == split]
        covered = sum(len(r["covered_units"]) for r in rows)
        required = sum(len(r["required_units"]) for r in rows)
        attainable = sum(r["budget_attainable_units"] for r in rows)
        metrics["information_units"] = {
            "covered": covered,
            "required": required,
            "recall": round(covered / required, 4),
            "budget_attainable": attainable,
            "recall_against_budget_bound": round(covered / attainable, 4)
            if attainable
            else 0,
            "complete_cases": sum(not r["missing_units"] for r in rows),
            "budget_infeasible_cases": sum(
                r["budget_attainable_units"] < len(r["required_units"]) for r in rows
            ),
        }
    return report


def run(root, *, morphology=None, baseline=False, development_only=False):
    root = Path(root).resolve()
    passages = load_passages(
        root / "data/retrieval/passages.json", corpus_path=root / CORPUS_PATH
    )
    protocol, book = load_round(root, passages)
    inputs = input_fingerprints(root)
    if baseline and any(
        sha256(root / p) != h for p, h in protocol["baseline_implementation"].items()
    ):
        raise ValueError("The baseline summarizer changed")
    cases = [
        c for c in book["cases"] if not development_only or c["split"] == "development"
    ]
    tokenizers = {"surface": SearchTokenizer()}
    if morphology is not None:
        tokenizers["fst_lemmas"] = SearchTokenizer(morphology)
    reports = {
        mode: evaluate_cases(cases, passages, tokenizer=tokenizer)
        for mode, tokenizer in tokenizers.items()
    }
    if input_fingerprints(root) != inputs:
        raise ValueError("Source/data changed during summary evaluation")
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
        "limits": "Authored information units and reference summaries, not independent expert/source-held-out gold. Budget pairs are dependent cases. Information-unit alternatives and reference text never enter the selector. Compare length and quote retention as well as coverage. No tuning after validation inspection.",
    }
    if not baseline and not development_only:
        path = root / BASELINE
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior.get("stage") != "baseline" or prior["protocol"] != protocol:
            raise ValueError("Candidate and baseline need identical frozen references")
        result["baseline_report_sha256"] = sha256(path)
        result["baseline_metrics"] = {
            mode: r["sets"] for mode, r in prior["reports"].items()
        }
    return result


def save(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-morphology", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    protected = {
        root / "data/evaluation/results.json",
        root / "data/evaluation/qa_paraphrase_evaluation.json",
    }
    if output in protected or (
        output == root / BASELINE and (not args.baseline or output.exists())
    ):
        raise ValueError("Preserve baseline and earlier evaluation outputs")
    engine = None
    if args.with_morphology:
        from ufleba_lens.morphology.analyzer import MorphologyAnalyzer

        engine = MorphologyAnalyzer.from_project(root)
    report = run(
        root,
        morphology=engine,
        baseline=args.baseline,
        development_only=args.development_only,
    )
    save(report, output)
    print(
        json.dumps(
            {
                mode: {
                    split: s
                    for split, s in r["sets"].items()
                    if not args.baseline or split == "development"
                }
                for mode, r in report["reports"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
