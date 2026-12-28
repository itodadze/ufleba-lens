"""Load source-checked development references; the runtime parser never calls this."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ufleba_lens.corpus import load_corpus
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.semantics.models import Analysis, Decision, Dependency, Edge, Node


@dataclass(frozen=True)
class Reference:
    sentence: dict
    construction: str
    expected: Analysis
    explanation: tuple[str, ...] = ()


def load_references(root):
    root = Path(root)
    book = json.loads(
        (root / "data/semantics/references.json").read_text(encoding="utf-8")
    )
    if book.get("schema_version") != "1.0" or not book.get("examples"):
        raise ValueError("Expected nonempty version 1.0 semantic references")
    corpus = load_corpus(root / CORPUS_PATH)
    sentences = {s["id"]: s for s in corpus["sentences"]}
    records, seen = [], set()
    for example in book["examples"]:
        identifier = example["sentence_id"]
        if identifier in seen or identifier not in sentences:
            raise ValueError("Reference sentence IDs must exist and be unique")
        seen.add(identifier)
        sentence = sentences[identifier]
        if (
            hashlib.sha256(sentence["text"].encode()).hexdigest()
            != example["source_sha256"]
        ):
            raise ValueError("Reference sentence changed; review token anchors first")
        expected = example["expected"]
        analysis = Analysis(
            sentence["text"],
            tuple(t["form"] for t in sentence["tokens"]),
            "supported",
            example["construction"],
            tuple(Dependency(*row) for row in expected["dependencies"]),
            tuple(
                Node(
                    n["id"],
                    n["kind"],
                    n["label"],
                    tuple(n["tokens"]),
                    tuple(sorted(n["properties"].items())),
                )
                for n in expected["nodes"]
            ),
            tuple(Edge(*row) for row in expected["edges"]),
            tuple(
                Decision(
                    tuple(tokens), interpretation, "Reviewed reference interpretation."
                )
                for tokens, interpretation in expected["decisions"]
            ),
            (book["note"],),
        ).validate()
        if analysis.unattached_tokens:
            raise ValueError(
                "Reference dependency graphs must cover all surface tokens"
            )
        explanation = example.get("review", {}).get("meaning", [])
        if not isinstance(explanation, list) or any(
            not isinstance(line, str) or not line.strip() for line in explanation
        ):
            raise ValueError("Reviewed explanations must contain nonempty text")
        records.append(
            Reference(sentence, example["construction"], analysis, tuple(explanation))
        )
    return tuple(records)
