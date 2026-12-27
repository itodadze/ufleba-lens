"""Validate authored references and quoted Georgian provenance, outside runtime."""

import json
from pathlib import Path

from ufleba_lens.corpus import load_corpus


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
    corpus = {
        s["id"]: s
        for s in load_corpus(root / "data/annotation_trial.json")["sentences"]
    }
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
