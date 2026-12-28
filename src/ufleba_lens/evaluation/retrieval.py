"""Reproducible BM25 diagnostics on authored development queries, not QA scores."""

import argparse
import hashlib
import json
from pathlib import Path

from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.hybrid import HybridIndex
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.retrieval.vector import VectorIndex


def _queries(path, passage_ids):
    book = json.loads(path.read_text(encoding="utf-8"))
    return validate_queries(book, passage_ids)


def validate_queries(book, passage_ids):
    if (
        book.get("schema_version") != "1.0"
        or not isinstance(book.get("queries"), list)
        or not book["queries"]
    ):
        raise ValueError("Expected nonempty version 1.0 retrieval queries")
    seen = set()
    for case in book["queries"]:
        if not isinstance(case, dict) or set(case) != {
            "id",
            "query",
            "relevant_passage_ids",
        }:
            raise ValueError("Query cases need id, query and relevant_passage_ids")
        if (
            any(
                not isinstance(case[k], str) or not case[k].strip()
                for k in ("id", "query")
            )
            or case["id"] in seen
        ):
            raise ValueError("Query IDs must be unique and query text nonempty")
        relevant = case["relevant_passage_ids"]
        if (
            not isinstance(relevant, list)
            or any(not isinstance(i, str) or i not in passage_ids for i in relevant)
            or len(relevant) != len(set(relevant))
        ):
            raise ValueError("Relevant passage IDs must be distinct existing passages")
        seen.add(case["id"])
    return book


def evaluate_index(index, cases, *, limit=5):
    rows, recalls, reciprocals, first_hits, no_matches = [], [], [], [], []
    for case in cases:
        hits = index.search(case["query"], limit=limit)
        ids = [h.passage.id for h in hits]
        relevant = set(case["relevant_passage_ids"])
        ranks = [i for i, identifier in enumerate(ids, 1) if identifier in relevant]
        if relevant:
            recalls.append(len(set(ids) & relevant) / len(relevant))
            reciprocals.append(1 / ranks[0] if ranks else 0)
            first_hits.append(bool(ranks and ranks[0] == 1))
        else:
            no_matches.append(not hits)
        rows.append(
            {
                **case,
                "query_terms": index.query_terms(case["query"]),
                "retrieved_ids": ids,
                "first_relevant_rank": ranks[0] if ranks else None,
                "scores": [round(h.score, 6) for h in hits],
            }
        )
    count = len(recalls)
    return {
        "method": index.method,
        "normalization": index.metadata["normalization"],
        "parameters": {**index.metadata, "limit": limit},
        "metrics": {
            "relevant_query_count": count,
            "top1_hits": sum(first_hits),
            "hit_at_1": round(sum(first_hits) / count, 4) if count else None,
            f"recall_at_{limit}": round(sum(recalls) / count, 4) if count else None,
            f"mrr_at_{limit}": round(sum(reciprocals) / count, 4) if count else None,
            "no_match_checks": len(no_matches),
            "no_match_checks_passed": sum(no_matches),
        },
        "cases": rows,
    }


def evaluate(root, *, morphology=None, encoder=None, limit=5):
    root = Path(root).resolve()
    passages = load_passages(
        root / "data/retrieval/passages.json",
        corpus_path=root / CORPUS_PATH,
    )
    book = _queries(root / "data/retrieval/queries.json", {p.id for p in passages})
    indexes = {"surface": BM25Index(passages)}
    if morphology is not None:
        indexes["fst_lemmas"] = BM25Index(
            passages, tokenizer=SearchTokenizer(morphology)
        )
    if encoder is not None:
        indexes["vector"] = VectorIndex(passages, encoder)
        indexes["hybrid"] = HybridIndex(
            indexes.get("fst_lemmas", indexes["surface"]), indexes["vector"]
        )
    modes = {
        name: evaluate_index(index, book["queries"], limit=limit)
        for name, index in indexes.items()
    }
    paraphrases = _queries(
        root / "data/retrieval/paraphrase_queries.json", {p.id for p in passages}
    )
    paths = [
        root / p
        for p in (
            "data/retrieval/passages.json",
            "data/retrieval/queries.json",
            "data/retrieval/paraphrase_queries.json",
            "data/corpus/annotated.json",
            "src/ufleba_lens/text.py",
            "src/ufleba_lens/corpus.py",
        )
    ]
    paths.extend((root / "src/ufleba_lens/retrieval").glob("*.py"))
    paths.append(Path(__file__))
    if morphology is not None:
        paths.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
        paths.extend((root / "data/fst/verbs/expanded").glob("*"))
        paths.extend((root / "data/fst/lexical").glob("*"))
        paths.extend(
            root / p
            for p in ("data/fst/expanded/nouns.csv", "data/fst/lexical_reviews.json")
        )
    return {
        "schema_version": "1.0",
        "passages": len(passages),
        "modes": modes,
        "paraphrases": {
            "note": paraphrases["note"],
            "modes": {
                name: evaluate_index(index, paraphrases["queries"], limit=limit)
                for name, index in indexes.items()
            },
        },
        "inputs": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
        "note": book["note"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surface-only", action="store_true")
    parser.add_argument(
        "--with-vectors",
        action="store_true",
        help="Compare the cached local embedding model and rank fusion as well",
    )
    args = parser.parse_args()
    morphology = None
    if not args.surface_only:
        from ufleba_lens.morphology.analyzer import MorphologyAnalyzer

        morphology = MorphologyAnalyzer.from_project(args.root)
    encoder = None
    if args.with_vectors:
        from ufleba_lens.retrieval.embeddings import E5Embedder

        encoder = E5Embedder.from_project(args.root)
    report = evaluate(args.root, morphology=morphology, encoder=encoder)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {name: value["metrics"] for name, value in report["modes"].items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
