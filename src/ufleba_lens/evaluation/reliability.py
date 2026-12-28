"""Frozen final reliability round for QA, evidence filtering and summary gaps."""

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from ufleba_lens.evaluation import qa, retrieval
from ufleba_lens.evaluation.protocol import environment, input_fingerprints, sha256
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.background import BackgroundSpace
from ufleba_lens.retrieval.evidence import (
    EvidenceIndex,
    EvidencePolicy,
    load_quality_config,
    passage_signals,
)
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.summarization.extractive import summarize

BASELINE = "data/evaluation/reliability_baseline_evaluation.json"


def load_round(root, passage_ids):
    root = Path(root)
    protocol = json.loads(
        (root / "data/evaluation/reliability_protocol.json").read_text(encoding="utf-8")
    )
    if protocol.get("schema_version") != "1.0" or set(
        protocol.get("references", {})
    ) != {"data/evaluation/reliability_checks.json"}:
        raise ValueError("Expected version 1.0 reliability protocol")
    for name, digest in {
        **protocol["references"],
        **protocol["protected_reports"],
    }.items():
        if sha256(root / name) != digest:
            raise ValueError(
                "Frozen reliability references or protected reports changed"
            )
    book = json.loads(
        (root / "data/evaluation/reliability_checks.json").read_text(encoding="utf-8")
    )
    for split in ("development", "validation"):
        qa.validate_checks(book["qa"][split], passage_ids)
        retrieval.validate_queries(book["retrieval"][split], passage_ids)
        seen = set()
        for c in book["summary"][split]:
            if (
                c["id"] in seen
                or not isinstance(c["query"], str)
                or not c["query"].strip()
                or type(c["target_sentences"]) is not int
                or c["target_sentences"] < 1
                or not set(c["passage_ids"]) <= passage_ids
            ):
                raise ValueError("Invalid reliability summary case")
            seen.add(c["id"])
    for section, field in (("qa", "text"), ("retrieval", "query")):
        from ufleba_lens.evaluation.protocol import text_key

        groups = {
            s: book[section][s]["questions" if section == "qa" else "queries"]
            for s in ("development", "validation")
        }
        if {text_key(c[field]) for c in groups["development"]} & {
            text_key(c[field]) for c in groups["validation"]
        }:
            raise ValueError("Development and validation questions overlap")
    return protocol, book


def build_checked(root, bm25, vector):
    weight, policy = load_quality_config(root, encoder_metadata=vector.encoder.metadata)
    return EvidenceIndex(
        HybridIndex(bm25, vector, bm25_weight=weight), bm25, vector, policy
    )


def recommend_policy(root, bm25, vector):
    """Pure development-only search; never read validation or write settings."""
    from ufleba_lens.qa.engine import canonical_query
    from ufleba_lens.qa.facts import RELATIONS, extract_facts

    root = Path(root)
    book = json.loads(
        (root / "data/evaluation/reliability_checks.json").read_text(encoding="utf-8")
    )
    cases = list(book["retrieval"]["development"]["queries"])
    # These earlier inspected cases are now development/regression evidence.
    cases.extend(
        json.loads((root / "data/evaluation/checks.json").read_text(encoding="utf-8"))[
            "retrieval"
        ]
    )
    for name in (
        "queries.json",
        "paraphrase_queries.json",
        "calibration_negatives.json",
    ):
        cases.extend(
            json.loads((root / "data/retrieval" / name).read_text(encoding="utf-8"))[
                "queries"
            ]
        )
    raw = HybridIndex(bm25, vector)
    negative_examples = tuple(
        dict.fromkeys(c["query"] for c in cases if not c["relevant_passage_ids"])
    )
    background = BackgroundSpace(vector.encoder, negative_examples)
    rows = [
        (
            c,
            [h.passage.id for h in raw.search(c["query"], limit=len(bm25.passages))],
            passage_signals(c["query"], bm25, vector, background=background),
        )
        for c in cases
    ]
    guards = []
    for relation, specification in RELATIONS.items():
        facts = extract_facts(bm25.passages, relation)
        if facts:
            ids = {f.passage.id for f in facts}
            guards.append(
                (
                    ids,
                    passage_signals(
                        canonical_query(specification),
                        bm25,
                        vector,
                        background=background,
                    ),
                )
            )
    positives = sum(bool(c["relevant_passage_ids"]) for c in cases)
    negatives = len(cases) - positives
    candidates = []
    for weighted, cosine, contrast, support, rerank, margin in product(
        (0.3, 0.4, 0.5, 0.6),
        (0.76, 0.78, 0.80, 0.82, 0.84),
        (0.02, 0.03, 0.04, 0.06),
        (0.0, 0.15, 0.25, 0.35),
        (False, True),
        (-0.04, -0.02, 0.0, 0.02),
    ):
        policy = EvidencePolicy(
            0.4,
            cosine,
            contrast,
            weighted,
            0.65,
            support,
            rerank,
            negative_examples,
            margin,
        )
        if not all(
            any(policy.accepts(signals[i]) for i in ids) for ids, signals in guards
        ):
            continue
        retained = rejected = first = 0
        for case, ranking, signals in rows:
            accepted = [i for i in ranking if policy.accepts(signals[i])]
            if rerank:
                accepted.sort(key=lambda i: -signals[i]["weighted_coverage"])
            relevant = set(case["relevant_passage_ids"])
            if relevant:
                retained += bool(relevant & set(accepted))
                first += bool(accepted and accepted[0] in relevant)
            else:
                rejected += not accepted
        if retained / positives >= 0.9:
            candidates.append(
                {
                    "policy": asdict(policy),
                    "positive_top1": first,
                    "positive_retained": retained,
                    "negative_rejected": rejected,
                    "balanced_top1_and_rejection": 0.5
                    * (first / positives + rejected / negatives),
                }
            )
    if not candidates:
        raise ValueError(
            "No development policy preserves canonical evidence and 90% retention"
        )
    best = max(
        candidates,
        key=lambda c: (
            c["balanced_top1_and_rejection"],
            c["positive_retained"],
            c["negative_rejected"],
            c["policy"]["min_weighted_coverage"],
            c["policy"]["min_contrast"],
        ),
    )
    return {
        **best,
        "positive_cases": positives,
        "negative_cases": negatives,
        "canonical_evidence_guards": len(guards),
        "eligible_candidates": len(candidates),
        "note": "Proposed using new development and previously inspected development/regression queries only. The new reliability validation split is excluded. Canonical extraction guards preserve evidence access, not independent gold accuracy. No settings were written.",
    }


def summary_checks(cases, passages, tokenizer):
    by_id = {p.id: p for p in passages}
    rows = []
    for c in cases:
        result = summarize(
            [by_id[i] for i in c["passage_ids"]],
            query=c["query"],
            target_sentences=c["target_sentences"],
            tokenizer=tokenizer,
        )
        payload = result.to_dict()
        review = bool(payload.get("review_passage_ids"))
        uncertainty = payload.get("coverage_status") == "uncertain_relevance"
        budget = bool(payload["omitted_passage_ids"])
        matched = all(
            actual == c[key]
            for key, actual in (
                ("expect_review", review),
                ("expect_uncertainty", uncertainty),
                ("expect_budget_warning", budget),
            )
            if key in c
        )
        rows.append(
            {
                **c,
                "matched": matched,
                "summary": payload,
                "exact_quotes": all(
                    s.text == by_id[s.passage_id].text[s.start : s.end]
                    for s in result.sentences
                ),
            }
        )
    return {
        "cases": rows,
        "matched": sum(r["matched"] for r in rows),
        "total": len(rows),
    }


def run(root, bm25, vector, *, baseline=False, development_only=False):
    root = Path(root).resolve()
    protocol, book = load_round(root, {p.id for p in bm25.passages})
    inputs = input_fingerprints(root)
    if baseline and any(
        sha256(root / p) != h for p, h in protocol["baseline_sources"].items()
    ):
        raise ValueError("Reliability baseline source changed")
    checked = build_checked(root, bm25, vector)
    answerer = Answerer(checked)
    reports = {}
    for split in (
        ("development",) if development_only else ("development", "validation")
    ):
        ir = retrieval.evaluate_index(checked, book["retrieval"][split]["queries"])
        for row in ir["cases"]:
            row["checks"] = checked.inspect(row["query"])["checks"]
        reports[split] = {
            "qa": qa.evaluate(root, answerer, checks=book["qa"][split]),
            "retrieval": ir,
            "summary": summary_checks(
                book["summary"][split], bm25.passages, bm25.tokenizer
            ),
        }
    regressions = None
    if not development_only:
        old = json.loads(
            (root / "data/evaluation/checks.json").read_text(encoding="utf-8")
        )
        para = json.loads(
            (root / "data/qa/paraphrase_validation.json").read_text(encoding="utf-8")
        )
        regressions = {
            "original_qa": qa.evaluate(root, answerer),
            "phase5_qa": qa.evaluate(root, answerer, checks=old["qa"]),
            "paraphrase_qa": qa.evaluate(root, answerer, checks=para),
            "phase5_retrieval": retrieval.evaluate_index(checked, old["retrieval"]),
        }
    if input_fingerprints(root) != inputs:
        raise ValueError("Source/data changed during reliability evaluation")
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
        "policy": checked.metadata,
        "reports": reports,
        "regressions": regressions,
        "limits": "Authored known-domain checks; statement controls are reused. No independent human or source-held-out test. Tune only on development; all inspected validation becomes regression material. Summary review flags are warnings, not semantic completeness detectors.",
    }
    if development_only:
        old_retrieval = retrieval.evaluate_index(
            checked,
            json.loads(
                (root / "data/evaluation/checks.json").read_text(encoding="utf-8")
            )["retrieval"],
        )
        print(
            "DEVELOPMENT RETRIEVAL REGRESSIONS",
            json.dumps(old_retrieval["metrics"]),
            flush=True,
        )
        for row in old_retrieval["cases"]:
            if row["relevant_passage_ids"] and row["first_relevant_rank"] is None:
                signals = passage_signals(row["query"], bm25, vector)
                print(
                    "DEVELOPMENT MISSED SOURCE",
                    row["id"],
                    {i: signals[i] for i in row["relevant_passage_ids"]},
                    flush=True,
                )
        result["development_regressions"] = {
            "retrieval": old_retrieval["metrics"],
            "original_qa": qa.evaluate(root, answerer)["metrics"],
            "paraphrase_qa": qa.evaluate(
                root,
                answerer,
                checks=json.loads(
                    (root / "data/qa/paraphrase_validation.json").read_text(
                        encoding="utf-8"
                    )
                ),
            )["metrics"],
        }
        print(
            "DEVELOPMENT QA REGRESSIONS",
            json.dumps(result["development_regressions"]),
            flush=True,
        )
        result["policy_proposal"] = recommend_policy(root, bm25, vector)
        print(
            "DEVELOPMENT POLICY PROPOSAL",
            json.dumps(result["policy_proposal"]),
            flush=True,
        )
    if not baseline and not development_only:
        p = root / BASELINE
        prior = json.loads(p.read_text(encoding="utf-8"))
        if prior["protocol"] != protocol or prior["stage"] != "baseline":
            raise ValueError("Baseline and candidate need identical frozen references")
        result["baseline_report_sha256"] = sha256(p)
        result["baseline_metrics"] = {
            s: {
                "qa": v["qa"]["metrics"],
                "retrieval": v["retrieval"]["metrics"],
                "summary": {
                    "matched": v["summary"]["matched"],
                    "total": v["summary"]["total"],
                },
            }
            for s, v in prior["reports"].items()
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
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    # Published snapshots are historical evidence; reruns belong in .cache/.
    if output.is_relative_to(root / "data"):
        raise ValueError("Preserve project data and reports; write reruns in .cache")
    from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
    from ufleba_lens.retrieval.bm25 import BM25Index
    from ufleba_lens.retrieval.embeddings import E5Embedder
    from ufleba_lens.retrieval.passages import load_passages
    from ufleba_lens.retrieval.tokenizer import SearchTokenizer
    from ufleba_lens.retrieval.vector import VectorIndex

    morphology = MorphologyAnalyzer.from_project(root)
    passages = load_passages(
        root / "data/retrieval/passages.json", corpus_path=root / CORPUS_PATH
    )
    bm25 = BM25Index(passages, tokenizer=SearchTokenizer(morphology))
    vector = VectorIndex(passages, E5Embedder.from_project(root))
    report = run(root, bm25, vector, development_only=args.development_only)
    save(report, output)
    print(
        json.dumps(
            {
                s: {
                    "qa": r["qa"]["metrics"],
                    "retrieval": r["retrieval"]["metrics"],
                    "summary": {
                        "matched": r["summary"]["matched"],
                        "total": r["summary"]["total"],
                    },
                }
                for s, r in report["reports"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
