"""One reproducible Phase 5 run, with shared morphology and explicit model options."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ufleba_lens.evaluation import (
    fol,
    morphology,
    qa,
    retrieval,
    semantics,
    spelling,
    summarization,
    translation_rules,
)
from ufleba_lens.evaluation.protocol import (
    audit_saved_reports,
    environment,
    input_fingerprints,
    known_input_overlap,
    load_checks,
    verify_frozen_references,
)
from ufleba_lens.fol.translator import translate as translate_fol
from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.spelling.checker import SpellChecker


def evaluate_fol_cases(cases):
    rows = []
    for case in cases:
        result = translate_fol(case["text"]).to_dict()
        rows.append(
            {
                **case,
                "actual_status": result["status"],
                "actual_ascii": result["ascii"],
                "matched": result["status"] == case["status"]
                and result["ascii"] == case["expected_ascii"],
                "notes": result["notes"],
            }
        )
    return {
        "cases": rows,
        "total": len(rows),
        "matched": sum(r["matched"] for r in rows),
        "expected_abstentions": sum(r["status"] != "supported" for r in rows),
        "actual_abstentions": sum(r["actual_status"] != "supported" for r in rows),
    }


def build_indexes(root, passages, engine, encoder=None):
    indexes = {
        "surface": BM25Index(passages),
        "fst_lemmas": BM25Index(passages, tokenizer=SearchTokenizer(engine)),
    }
    if encoder is not None:
        from ufleba_lens.retrieval.evidence import EvidenceIndex, load_quality_config
        from ufleba_lens.retrieval.hybrid import HybridIndex
        from ufleba_lens.retrieval.vector import VectorIndex

        vector = VectorIndex(passages, encoder)
        weight, policy = load_quality_config(root, encoder_metadata=encoder.metadata)
        hybrid = HybridIndex(indexes["fst_lemmas"], vector, bm25_weight=weight)
        indexes.update(
            vector=vector,
            hybrid=hybrid,
            deployed_hybrid=EvidenceIndex(
                hybrid, indexes["fst_lemmas"], vector, policy
            ),
        )
    return indexes


def run(root, *, engine=None, encoder=None, translation_model=None, progress=print):
    root = Path(root).resolve()
    frozen = verify_frozen_references(root)
    before = input_fingerprints(root)
    passages = load_passages(
        root / "data/retrieval/passages.json", corpus_path=root / CORPUS_PATH
    )
    checks = load_checks(root, {p.id for p in passages})
    overlap = known_input_overlap(root, checks)
    if overlap:
        raise ValueError(
            f"Prospective checks duplicate known development inputs: {overlap}"
        )
    progress("Building shared morphology…")
    engine = engine or MorphologyAnalyzer.from_project(root)
    progress("Evaluating morphology, correction and meaning…")
    checker = SpellChecker.from_project(root, morphology=engine)
    training = json.loads((root / CORPUS_PATH).read_text(encoding="utf-8"))["sentences"]
    reports = {
        "morphology": morphology.evaluate_project(root, analyzer=engine),
        "spelling": {
            "development": spelling.evaluate_project(root, checker=checker)[
                "diagnostics"
            ],
            "prospective": spelling.evaluate_cases(
                checker,
                checks["spelling"],
                training_texts=[s["text"] for s in training],
            ),
        },
        "semantics": {
            "development": semantics.evaluate(root, morphology=engine),
            "prospective": semantics.evaluate_coverage_cases(
                checks["semantics"], engine
            ),
        },
        "fol": {
            "development": fol.evaluate(root),
            "prospective": evaluate_fol_cases(checks["fol"]),
        },
    }
    progress("Evaluating summaries and retrieval…")
    reports["summarization"] = {
        "surface": summarization.evaluate(root),
        "fst_lemmas": summarization.evaluate(root, morphology=engine),
    }
    indexes = build_indexes(root, passages, engine, encoder)
    reports["retrieval"] = {
        "development": retrieval.evaluate(root, morphology=engine, encoder=encoder),
        "prospective": {
            name: retrieval.evaluate_index(index, checks["retrieval"])
            for name, index in indexes.items()
        },
    }
    progress("Evaluating QA, evidence and controlled translation…")
    reports["qa"] = {}
    for name in ("surface", "deployed_hybrid"):
        if name in indexes:
            answerer = Answerer(indexes[name])
            reports["qa"][name] = {
                "development": qa.evaluate(root, answerer),
                "prospective": qa.evaluate(root, answerer, checks=checks["qa"]),
            }
    reports["translation"] = {"controlled": translation_rules.evaluate(root)}
    if translation_model is not None:
        from ufleba_lens.evaluation.translation_models import evaluate

        progress("Evaluating cached pretrained/hybrid translation…")
        reports["translation"]["final_reference_check"] = evaluate(
            root,
            translation_model,
            cache_path=root / ".cache/translation/final_checks_predictions.json",
            benchmark_name="final_checks.json",
        )
    after = input_fingerprints(root)
    if after != before:
        raise ValueError(
            "Source or data files changed during evaluation; rerun on a stable tree"
        )
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "protocol": checks["protocol"],
        "frozen_references": frozen,
        "known_exact_input_overlap": overlap,
        "historical_report_audit": audit_saved_reports(root),
        "environment": environment(),
        "options": {
            "local_vectors": encoder is not None,
            "local_translation": translation_model is not None,
        },
        "not_evaluated": (
            []
            if encoder is not None
            else ["Pretrained vector/hybrid retrieval and deployed hybrid QA"]
        )
        + ([] if translation_model is not None else ["Pretrained/hybrid translation"]),
        "scope": "Scenario A text pipeline. ASR/TTS and WER/CER are outside this run. Corpus recall and old fixtures are development evidence; prospective inputs are assistant-authored recombinations over known topics. Model pretraining overlap is unknown. After the first inspected run, these become regression checks. Scores are not legal validity or independent human quality judgments.",
        "inputs": before,
        "reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-vectors", action="store_true")
    parser.add_argument("--with-translation", action="store_true")
    args = parser.parse_args()
    if (
        args.output.resolve() == args.root.resolve() / "data/evaluation/results.json"
        and args.output.exists()
    ):
        raise ValueError(
            "Preserve the first Phase 5 baseline; choose a different output path"
        )
    encoder, model = None, None
    if args.with_vectors:
        from ufleba_lens.retrieval.embeddings import E5Embedder

        encoder = E5Embedder.from_project(args.root)
    if args.with_translation:
        from ufleba_lens.translation.backends.local import LocalTranslator

        model = LocalTranslator.from_project(args.root)
    report = run(
        args.root,
        encoder=encoder,
        translation_model=model,
        progress=lambda message: print(message, flush=True),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    pending.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pending.replace(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
