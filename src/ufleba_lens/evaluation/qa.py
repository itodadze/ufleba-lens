"""Development QA checks: answer values, source sets, abstention and logic labels."""

import argparse
import hashlib
import json
from pathlib import Path

from ufleba_lens.evaluation.metrics import precision_recall_f1
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.qa.facts import RELATIONS
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages


def load_checks(path, passage_ids):
    book = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_checks(book, passage_ids)


def validate_checks(book, passage_ids):
    if not isinstance(book, dict) or book.get("schema_version") != "1.0":
        raise ValueError("Expected version 1.0 QA checks")
    seen = set()
    for section in ("questions", "statements"):
        cases = book.get(section)
        if not isinstance(cases, list) or not cases:
            raise ValueError("QA check sections must be nonempty lists")
        for case in cases:
            if not isinstance(case, dict) or not all(
                isinstance(case.get(k), str) and case[k].strip() for k in ("id", "text")
            ):
                raise ValueError("Check cases need nonempty id and text")
            if case["id"] in seen:
                raise ValueError("Check IDs must be unique")
            seen.add(case["id"])
            ids = case.get("passage_ids")
            if (
                not isinstance(ids, list)
                or any(not isinstance(i, str) or i not in passage_ids for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("Evidence IDs must be distinct existing passages")
            if section == "questions":
                if (
                    case.get("status")
                    not in {
                        "answered",
                        "partial",
                        "unsupported",
                        "insufficient_evidence",
                    }
                    or not isinstance(case.get("facts"), dict)
                    or not set(case["facts"]) <= set(RELATIONS)
                ):
                    raise ValueError(
                        "Question cases need valid status and expected facts"
                    )
            elif case.get("truth") not in {"supported", "contradicted", "unknown"}:
                raise ValueError("Statement cases need a three-valued truth label")
    return book


def _fact_pairs(facts):
    """Preserve value types: a boolean fact is not a numeric count."""
    return {(k, json.dumps(v, sort_keys=True)) for k, v in facts.items()}


def evaluate(root, answerer, *, checks=None):
    root = Path(root).resolve()
    passage_ids = {p.id for p in answerer.retriever.passages}
    book = (
        load_checks(root / "data/qa/checks.json", passage_ids)
        if checks is None
        else validate_checks(checks, passage_ids)
    )
    questions, statements, exact_quotes = [], [], []
    for case in book["questions"]:
        result = answerer.answer(case["text"])
        actual = {
            p["relation"]: p["value"]
            for p in result["parts"]
            if p["status"] == "resolved"
        }
        matched = (
            result["status"] == case["status"]
            and _fact_pairs(actual) == _fact_pairs(case["facts"])
            and set(result["evidence_passage_ids"]) == set(case["passage_ids"])
        )
        questions.append(
            {
                **case,
                "actual_status": result["status"],
                "actual_facts": actual,
                "actual_passage_ids": result["evidence_passage_ids"],
                "matched": matched,
                "derived": result["composition"] is not None
                and result["composition"].get("kind") == "scoped_inference",
                "composition_kind": result["composition"]["kind"]
                if result["composition"]
                else None,
                "hops": [
                    {k: v for k, v in h.items() if k != "facts"} for h in result["hops"]
                ],
            }
        )
        for part in result["parts"]:
            for e in part["evidence"]:
                exact_quotes.append(
                    e["quote"] == e["passage"]["text"][e["start"] : e["end"]]
                )
    for case in book["statements"]:
        result = answerer.verify(case["text"])
        statements.append(
            {
                **case,
                "actual_truth": result["truth"],
                "actual_passage_ids": result["evidence_passage_ids"],
                "matched": result["truth"] == case["truth"]
                and set(result["evidence_passage_ids"]) == set(case["passage_ids"]),
            }
        )
    paths = [
        root / "data/qa/checks.json",
        root / "data/retrieval/passages.json",
        root / "data/retrieval/quality_config.json",
        root / CORPUS_PATH,
        root / "src/ufleba_lens/text.py",
        root / "src/ufleba_lens/summarization/sentences.py",
        root / "src/ufleba_lens/evaluation/qa.py",
    ]
    paths.extend((root / "src/ufleba_lens/qa").glob("*.py"))
    paths.extend((root / "src/ufleba_lens/retrieval").glob("*.py"))
    if "encoder" in answerer.retriever.metadata:
        paths.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
        paths.extend((root / "data/fst").rglob("*.csv"))
        paths.append(root / "data/fst/lexical_reviews.json")
    multi = [r for r in questions if len(r["passage_ids"]) > 1]
    fact_counts, evidence_counts = [0, 0, 0], [0, 0, 0]
    for row in questions:
        expected = _fact_pairs(row["facts"])
        actual = _fact_pairs(row["actual_facts"])
        for counts, gold, found in (
            (fact_counts, expected, actual),
            (evidence_counts, set(row["passage_ids"]), set(row["actual_passage_ids"])),
        ):
            for index, value in enumerate(
                (len(gold & found), len(found - gold), len(gold - found))
            ):
                counts[index] += value
    abstentions = [
        r for r in questions if r["status"] in {"unsupported", "insufficient_evidence"}
    ]
    return {
        "schema_version": "1.0",
        "note": book["note"],
        "retrieval": {
            "method": answerer.retriever.method,
            **answerer.retriever.metadata,
            "limit_per_hop": answerer.limit,
        },
        "metrics": {
            "question_cases": len(questions),
            "strict_question_matches": sum(r["matched"] for r in questions),
            "multi_passage_questions": len(multi),
            "multi_passage_matches": sum(r["matched"] for r in multi),
            "derived_conclusions": sum(r["derived"] for r in questions),
            "evidence_compositions": sum(
                r["composition_kind"] is not None for r in questions
            ),
            "abstention_cases": len(abstentions),
            "abstention_matches": sum(r["matched"] for r in abstentions),
            "statement_cases": len(statements),
            "strict_statement_matches": sum(r["matched"] for r in statements),
            "cited_quotes": len(exact_quotes),
            "exact_cited_quotes": sum(exact_quotes),
            "fact_slots": precision_recall_f1(*fact_counts),
            "question_evidence": precision_recall_f1(*evidence_counts),
        },
        "questions": questions,
        "statements": statements,
        "inputs": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    }


def build_answerer(root, *, with_vectors=False):
    root = Path(root)
    passages = load_passages(
        root / "data/retrieval/passages.json",
        corpus_path=root / CORPUS_PATH,
    )
    if not with_vectors:
        return Answerer(BM25Index(passages))
    from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
    from ufleba_lens.retrieval.embeddings import E5Embedder
    from ufleba_lens.retrieval.evidence import EvidenceIndex, load_quality_config
    from ufleba_lens.retrieval.hybrid import HybridIndex
    from ufleba_lens.retrieval.tokenizer import SearchTokenizer
    from ufleba_lens.retrieval.vector import VectorIndex

    bm25 = BM25Index(
        passages, tokenizer=SearchTokenizer(MorphologyAnalyzer.from_project(root))
    )
    vector = VectorIndex(passages, E5Embedder.from_project(root))
    weight, policy = load_quality_config(root, encoder_metadata=vector.encoder.metadata)
    return Answerer(
        EvidenceIndex(
            HybridIndex(bm25, vector, bm25_weight=weight), bm25, vector, policy
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--with-vectors",
        action="store_true",
        help="Use the deployed FST/hybrid/relevance pipeline with the cached model",
    )
    args = parser.parse_args()
    report = evaluate(
        args.root, build_answerer(args.root, with_vectors=args.with_vectors)
    )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
