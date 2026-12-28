"""Validate authored references and quoted Georgian provenance, outside runtime."""

import json
from pathlib import Path

from ufleba_lens.corpus import load_corpus
from ufleba_lens.paths import CORPUS_PATH


def load_checks(root):
    root = Path(root)
    book = json.loads(
        (root / "data/translation/checks.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(book, dict)
        or book.get("schema_version") != "1.0"
        or not isinstance(book.get("note"), str)
    ):
        raise ValueError("Expected version 1.0 translation checks")
    corpus = {s["id"]: s for s in load_corpus(root / CORPUS_PATH)["sentences"]}
    seen = set()
    for group in ("development", "generalization", "rejections"):
        rows = book.get(group)
        if not isinstance(rows, list) or not rows:
            raise ValueError("Translation check groups must be nonempty lists")
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("id"), str)
                or not row["id"].strip()
                or row["id"] in seen
            ):
                raise ValueError("Translation check IDs must be nonempty and unique")
            seen.add(row["id"])
            if group == "rejections":
                if (
                    set(row) != {"id", "language", "text", "status"}
                    or row["language"] not in {"ka", "en"}
                    or row["status"] not in {"unsupported", "ambiguous"}
                    or not isinstance(row["text"], str)
                    or not row["text"].strip()
                ):
                    raise ValueError("Malformed rejection case")
                continue
            if (
                set(row) != {"id", "ka", "en", "expected", "corpus_id"}
                or any(
                    not isinstance(row.get(k), str) or not row[k].strip()
                    for k in ("ka", "en")
                )
                or not isinstance(row.get("expected"), dict)
                or not row["expected"]
            ):
                raise ValueError(
                    "Translation pairs need both languages and expected semantic slots"
                )
            if row["corpus_id"] is not None:
                if not isinstance(row["corpus_id"], str):
                    raise ValueError("Corpus IDs must be strings or null")
                sentence = corpus.get(row["corpus_id"])
                if (
                    sentence is None
                    or sentence["text"] != row["ka"]
                    or sentence["source"]["provenance"] != "quoted"
                ):
                    raise ValueError(
                        "Quoted Georgian references must match the corpus exactly"
                    )
    return book


def slot_matches(meaning, expected):
    if meaning is None:
        return False
    payload = json.loads(json.dumps(meaning.to_dict()))
    for key, value in expected.items():
        actual = payload
        for part in key.split("."):
            if not isinstance(actual, dict) or part not in actual:
                return False
            actual = actual[part]
        if type(actual) is not type(value) or actual != value:
            return False
    return True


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
    corpus = {s["id"]: s for s in load_corpus(root / CORPUS_PATH)["sentences"]}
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
