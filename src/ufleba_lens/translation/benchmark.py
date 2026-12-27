"""Validate the frozen broad-coverage reference pairs; never used by inference."""

import json
from pathlib import Path

from ufleba_lens.corpus import load_corpus


def load_benchmark(root, filename="benchmark.json"):
    root = Path(root)
    book = json.loads(
        (root / "data/translation" / filename).read_text(encoding="utf-8")
    )
    if (
        not isinstance(book, dict)
        or book.get("schema_version") != "1.0"
        or not isinstance(book.get("cases"), list)
        or not book["cases"]
    ):
        raise ValueError("Expected a nonempty version 1.0 translation benchmark")
    corpus = {
        s["id"]: s
        for s in load_corpus(root / "data/annotation_trial.json")["sentences"]
    }
    seen, texts = set(), {"ka": set(), "en": set()}
    for row in book["cases"]:
        if not isinstance(row, dict) or set(row) != {
            "id",
            "split",
            "corpus_id",
            "ka",
            "en",
        }:
            raise ValueError("Malformed benchmark pair")
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise ValueError("Benchmark IDs must be nonempty and unique")
        seen.add(row["id"])
        if row["split"] not in {"development", "evaluation"}:
            raise ValueError("Unknown benchmark split")
        for lang in ("ka", "en"):
            if (
                not isinstance(row[lang], str)
                or not row[lang].strip()
                or row[lang] in texts[lang]
            ):
                raise ValueError(
                    "Benchmark texts must be nonempty and unique in each language"
                )
            texts[lang].add(row[lang])
        if row["corpus_id"] is not None and (
            not isinstance(row["corpus_id"], str)
            or row["corpus_id"] not in corpus
            or row["ka"] != corpus[row["corpus_id"]]["text"]
        ):
            raise ValueError(
                "Benchmark Georgian quotation must match its corpus sentence"
            )
    if {row["split"] for row in book["cases"]} not in (
        {"development", "evaluation"},
        {"evaluation"},
    ):
        raise ValueError("An evaluation split is required")
    return book
