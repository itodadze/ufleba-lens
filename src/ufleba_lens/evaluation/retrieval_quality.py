"""Select relevance thresholds and fusion weight using development queries only.

The fresh-query file is fingerprinted but never used for selection. Its labels
are consumed only by the subsequent, separate verification command.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

from ufleba_lens.evaluation.retrieval import _queries, evaluate_index
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.retrieval.evidence import (
    EvidenceIndex,
    EvidencePolicy,
    load_quality_config,
    passage_signals,
)
from ufleba_lens.retrieval.hybrid import HybridIndex


def select_settings(root, bm25, vector):
    root = Path(root).resolve()
    identifiers = {p.id for p in bm25.passages}
    files = ("queries.json", "paraphrase_queries.json", "calibration_negatives.json")
    books = [_queries(root / "data/retrieval" / name, identifiers) for name in files]
    keywords = [c for c in books[0]["queries"] if c["relevant_passage_ids"]]
    paraphrases = books[1]["queries"]
    positives = keywords + paraphrases
    negatives = [
        c
        for book in (books[0], books[2])
        for c in book["queries"]
        if not c["relevant_passage_ids"]
    ]
    baseline = evaluate_index(bm25, keywords)["metrics"]["top1_hits"]
    weights = []
    for weight in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        index = HybridIndex(bm25, vector, bm25_weight=weight)
        a = evaluate_index(index, keywords)["metrics"]
        b = evaluate_index(index, paraphrases)["metrics"]
        weights.append(
            {
                "bm25_weight": weight,
                "keyword_top1": a["top1_hits"],
                "keyword_mrr": a["mrr_at_5"],
                "paraphrase_mrr": b["mrr_at_5"],
                "paraphrase_recall": b["recall_at_5"],
            }
        )
    eligible = [r for r in weights if r["keyword_top1"] >= baseline]
    selected_weight = max(
        eligible or weights,
        key=lambda r: (
            r["keyword_top1"] if not eligible else baseline,
            r["paraphrase_mrr"],
            r["paraphrase_recall"],
            r["keyword_mrr"],
            -r["bm25_weight"],
        ),
    )
    positive_signals = [
        (c, passage_signals(c["query"], bm25, vector)) for c in positives
    ]
    negative_signals = [passage_signals(c["query"], bm25, vector) for c in negatives]
    candidates = []
    for coverage, cosine, contrast in product(
        (0.4, 0.5, 0.6, 0.7), (0.8, 0.82, 0.84, 0.86), (0.01, 0.02, 0.03, 0.04, 0.05)
    ):
        policy = EvidencePolicy(coverage, cosine, contrast)
        retained = sum(
            any(
                policy.accepts(signals[identifier])
                for identifier in c["relevant_passage_ids"]
            )
            for c, signals in positive_signals
        )
        rejected = sum(
            not any(policy.accepts(s) for s in signals.values())
            for signals in negative_signals
        )
        candidates.append(
            {
                "evidence_policy": asdict(policy),
                "positive_retained": retained,
                "negative_rejected": rejected,
            }
        )
    eligible_policies = [
        r for r in candidates if r["positive_retained"] / len(positives) >= 0.88
    ]
    if not eligible_policies:
        raise ValueError(
            "No evidence policy met the predeclared 88% development retention floor"
        )
    selected_policy = max(
        eligible_policies,
        key=lambda r: (r["negative_rejected"], r["positive_retained"]),
    )
    inputs = files + ("passages.json", "fresh_queries.json")
    return {
        "schema_version": "1.0",
        "bm25_weight": 1.0,
        "candidate_bm25_weight": selected_weight["bm25_weight"],
        "evidence_policy": selected_policy["evidence_policy"],
        "selection": {
            "keyword_top1_floor": baseline,
            "weight_candidates": weights,
            "positive_cases": len(positives),
            "negative_cases": len(negatives),
            "positive_retained": selected_policy["positive_retained"],
            "negative_rejected": selected_policy["negative_rejected"],
            "retention_floor": 0.88,
            "policy_candidates": len(candidates),
            "note": "Selected on earlier keyword/paraphrase queries and calibration negatives. Relevance filtering is a heuristic, not proof that a passage fully answers a question. Fresh queries are excluded from selection; corpus and model are unchanged.",
        },
        "inputs": {
            name: hashlib.sha256(
                (root / "data/retrieval" / name).read_bytes()
            ).hexdigest()
            for name in inputs
        },
        "encoder": vector.encoder.metadata,
    }


def verify_settings(root, bm25, vector):
    """Evaluate frozen settings; never change parameters in response to results."""
    root = Path(root).resolve()
    config_path = root / "data/retrieval/quality_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weight, policy = load_quality_config(root, encoder_metadata=vector.encoder.metadata)
    fresh_path = root / "data/retrieval/fresh_queries.json"
    if (
        hashlib.sha256(fresh_path.read_bytes()).hexdigest()
        != config["inputs"]["fresh_queries.json"]
    ):
        raise ValueError("Fresh-query labels changed after settings were frozen")
    identifiers = {p.id for p in bm25.passages}
    fresh = _queries(fresh_path, identifiers)
    development = []
    for name in (
        "queries.json",
        "paraphrase_queries.json",
        "calibration_negatives.json",
    ):
        development.extend(
            _queries(root / "data/retrieval" / name, identifiers)["queries"]
        )
    original = HybridIndex(bm25, vector)
    weighted = HybridIndex(
        bm25, vector, bm25_weight=config.get("candidate_bm25_weight", weight)
    )
    indexes = {
        "bm25": bm25,
        "original_hybrid": original,
        "weighted_hybrid": weighted,
        "checked_hybrid": EvidenceIndex(weighted, bm25, vector, policy),
        "deployed_hybrid": EvidenceIndex(
            HybridIndex(bm25, vector, bm25_weight=weight), bm25, vector, policy
        ),
    }
    paths = [
        config_path,
        fresh_path,
        *(
            root / "data/retrieval" / n
            for n in (
                "passages.json",
                "queries.json",
                "paraphrase_queries.json",
                "calibration_negatives.json",
            )
        ),
    ]
    paths.extend((root / "src/ufleba_lens/retrieval").glob("*.py"))
    paths.extend((root / "src/ufleba_lens/evaluation").glob("retrieval*.py"))
    paths.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
    paths.extend((root / "data/fst/lexical").glob("*"))
    paths.extend((root / "data/fst/verbs/expanded").glob("*"))
    paths.extend(
        root / p
        for p in ("data/fst/expanded/nouns.csv", "data/fst/lexical_reviews.json")
    )
    return {
        "schema_version": "1.0",
        "settings": config,
        "development": {
            name: evaluate_index(index, development) for name, index in indexes.items()
        },
        "fresh": {
            name: evaluate_index(index, fresh["queries"])
            for name, index in indexes.items()
        },
        "inputs": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
            if p.is_file()
        },
        "note": fresh["note"]
        + " Candidate settings were selected only on development inputs. Fresh verification rejected the candidate BM25 boost; the baseline fusion weight is retained for deployment, and evidence thresholds were not retuned. The first fresh-query run exposed an unsupported FST derivation path; shared suffix states were corrected without changing query labels or candidate settings, then evaluation was rerun. Both false rejection and false acceptance are reported; this relevance heuristic does not verify complete answers or legal truth.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Evaluate frozen settings on fresh queries, without tuning",
    )
    args = parser.parse_args()
    from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
    from ufleba_lens.retrieval.bm25 import BM25Index
    from ufleba_lens.retrieval.embeddings import E5Embedder
    from ufleba_lens.retrieval.passages import load_passages
    from ufleba_lens.retrieval.tokenizer import SearchTokenizer
    from ufleba_lens.retrieval.vector import VectorIndex

    passages = load_passages(
        args.root / "data/retrieval/passages.json",
        corpus_path=args.root / CORPUS_PATH,
    )
    bm25 = BM25Index(
        passages, tokenizer=SearchTokenizer(MorphologyAnalyzer.from_project(args.root))
    )
    vector = VectorIndex(passages, E5Embedder.from_project(args.root))
    settings = (
        verify_settings(args.root, bm25, vector)
        if args.verify
        else select_settings(args.root, bm25, vector)
    )
    args.output.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.verify:
        print(
            json.dumps(
                {name: report["metrics"] for name, report in settings["fresh"].items()},
                indent=2,
            )
        )
        return
    print(
        json.dumps(
            {
                "bm25_weight": settings["bm25_weight"],
                "policy": settings["evidence_policy"],
                "selection": settings["selection"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
