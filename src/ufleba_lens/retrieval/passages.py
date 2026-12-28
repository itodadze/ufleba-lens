"""Load curated search passages and verify their links to the annotated corpus.

Text is quoted evidence; titles and context are editorial metadata. Validation
checks structure and provenance alignment, not whether a legal rule is current
or whether an excerpt contains every qualification in its original document.
"""

import argparse
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from ufleba_lens.corpus import load_corpus
from ufleba_lens.paths import CORPUS_PATH

TOPICS = frozenset(
    {
        "guarantees",
        "defective_goods",
        "withdrawal",
        "refunds",
        "delivery",
        "pricing",
        "complaints",
        "online_orders",
        "personal_data",
        "consumer_information",
        "unfair_practices",
        "payment_safety",
        "research_findings",
    }
)


class PassageError(ValueError):
    """Invalid passage data, with a field path or source-file location."""


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    publisher: str
    url: str
    kind: str
    collected_on: str
    license: str | None


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    topic: str
    text: str
    source: Source
    source_locations: tuple[str, ...]
    corpus_sentence_ids: tuple[str, ...]
    context: str


def _object(value, keys, path):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise PassageError(f"{path}: expected fields {', '.join(sorted(keys))}")
    return value


def _text(value, path, *, georgian=False):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise PassageError(f"{path}: expected nonempty text without outer whitespace")
    if unicodedata.normalize("NFC", value) != value:
        raise PassageError(f"{path}: expected NFC-normalized text")
    if georgian and not any(
        unicodedata.name(c, "").startswith("GEORGIAN") for c in value
    ):
        raise PassageError(f"{path}: expected Georgian text")
    return value


def _list(value, path):
    if not isinstance(value, list) or not value:
        raise PassageError(f"{path}: expected a nonempty list")
    return value


def _strings(value, path):
    values = tuple(_text(v, f"{path}[{i}]") for i, v in enumerate(_list(value, path)))
    if len(set(values)) != len(values):
        raise PassageError(f"{path}: duplicate values")
    return values


def _sources(rows):
    sources = {}
    for i, row in enumerate(_list(rows, "$.sources")):
        path = f"$.sources[{i}]"
        _object(row, Source.__dataclass_fields__, path)
        for key in row:
            if key != "license":
                _text(row[key], f"{path}.{key}", georgian=key == "title")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", row["id"]) or row["id"] in sources:
            raise PassageError(f"{path}.id: expected a unique source ID")
        try:
            url = urlsplit(row["url"])
            _ = url.port  # Access also validates a supplied port.
        except ValueError as error:
            raise PassageError(f"{path}.url: malformed source URL") from error
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or any(c.isspace() for c in row["url"])
        ):
            raise PassageError(f"{path}.url: expected an HTTPS source URL")
        if row["kind"] not in {
            "law",
            "agency_guidance",
            "educational",
            "research",
            "news_report",
        }:
            raise PassageError(f"{path}.kind: unsupported source kind")
        try:
            if (
                date.fromisoformat(row["collected_on"]).isoformat()
                != row["collected_on"]
            ):
                raise ValueError
        except ValueError as error:
            raise PassageError(f"{path}.collected_on: expected YYYY-MM-DD") from error
        if row["license"] is not None:
            _text(row["license"], f"{path}.license")
        sources[row["id"]] = Source(**row)
    return sources


def _parse(data, corpus):
    _object(data, {"schema_version", "description", "sources", "passages"}, "$")
    if data["schema_version"] != "1.0":
        raise PassageError("$.schema_version: expected '1.0'")
    _text(data["description"], "$.description")
    sources = _sources(data["sources"])
    sentences = {s["id"]: s for s in corpus["sentences"]}
    passages, seen_ids, seen_texts = [], set(), set()
    keys = {
        "id",
        "title",
        "topic",
        "text",
        "source_id",
        "source_locations",
        "corpus_sentence_ids",
        "context",
    }
    for i, row in enumerate(_list(data["passages"], "$.passages")):
        path = f"$.passages[{i}]"
        _object(row, keys, path)
        for key in keys - {"source_locations", "corpus_sentence_ids"}:
            _text(row[key], f"{path}.{key}", georgian=key in {"title", "text"})
        if not re.fullmatch(r"P[0-9]{3}", row["id"]) or row["id"] in seen_ids:
            raise PassageError(f"{path}.id: expected a unique passage ID such as P001")
        if row["topic"] not in TOPICS:
            raise PassageError(f"{path}.topic: unsupported topic")
        if row["source_id"] not in sources:
            raise PassageError(f"{path}.source_id: unknown source")
        source = sources[row["source_id"]]
        ids = _strings(row["corpus_sentence_ids"], f"{path}.corpus_sentence_ids")
        locations = _strings(row["source_locations"], f"{path}.source_locations")
        if any(identifier not in sentences for identifier in ids):
            raise PassageError(f"{path}.corpus_sentence_ids: unknown corpus sentence")
        selected = [sentences[identifier] for identifier in ids]
        if any(
            s["source"]["provenance"] != "quoted"
            or s["genre"] not in {"legal", "informative", "scientific"}
            for s in selected
        ):
            raise PassageError(
                f"{path}: passages require quoted legal, informative or scientific evidence"
            )
        if any(
            (s["genre"] == "scientific") != (source.kind == "research")
            for s in selected
        ):
            raise PassageError(
                f"{path}: scientific evidence must retain its research source kind"
            )
        if any(
            (s["source"]["url"], s["source"]["collected_on"], s["source"]["license"])
            != (source.url, source.collected_on, source.license)
            for s in selected
        ):
            raise PassageError(
                f"{path}.source_id: source metadata differs from the corpus"
            )
        expected_locations = tuple(
            dict.fromkeys(s["source"]["location"] for s in selected)
        )
        if locations != expected_locations:
            raise PassageError(
                f"{path}.source_locations: locations differ from the corpus"
            )
        expected_text = " ".join(" ".join(s["text"].split()) for s in selected)
        if row["text"] != expected_text:
            raise PassageError(
                f"{path}.text: text differs from its ordered corpus sentences"
            )
        expected_context = " ".join(dict.fromkeys(s["context"] for s in selected))
        if row["context"] != expected_context:
            raise PassageError(
                f"{path}.context: preserve the corpus context and qualifications"
            )
        text_key = " ".join(row["text"].casefold().split()).rstrip(".!?…")
        if text_key in seen_texts:
            raise PassageError(f"{path}.text: duplicate passage text")
        seen_ids.add(row["id"])
        seen_texts.add(text_key)
        passages.append(
            Passage(
                row["id"],
                row["title"],
                row["topic"],
                row["text"],
                source,
                locations,
                ids,
                row["context"],
            )
        )
    if {p.source.id for p in passages} != set(sources):
        raise PassageError("$.sources: unused source records")
    return tuple(passages)


def validate_passages(data, corpus):
    """Validate passage records against an already validated corpus, without edits."""
    _parse(data, corpus)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PassageError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_passages(path, *, corpus_path):
    """Load immutable, source-linked passages; reject changed or invented quotes."""
    path = Path(path)
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
        )
        return _parse(data, load_corpus(corpus_path))
    except (OSError, UnicodeError, ValueError) as error:
        raise PassageError(f"{path}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    args = parser.parse_args()
    try:
        passages = load_passages(
            args.root / "data/retrieval/passages.json",
            corpus_path=args.root / CORPUS_PATH,
        )
    except PassageError as error:
        parser.exit(2, f"error: {error}\n")
    print(
        json.dumps(
            {
                "passages": len(passages),
                "corpus_sentences": len(
                    {sid for p in passages for sid in p.corpus_sentence_ids}
                ),
                "sources": len({p.source.id for p in passages}),
                "topics": dict(sorted(Counter(p.topic for p in passages).items())),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
