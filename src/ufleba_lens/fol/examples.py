"""Review examples and provenance; never imported by the runtime translator."""

import json
from dataclasses import dataclass
from pathlib import Path

from ufleba_lens.corpus import load_corpus
from ufleba_lens.paths import CORPUS_PATH


@dataclass(frozen=True)
class Example:
    id: str
    construction: str
    origin: str
    sentence_id: str | None
    text: str
    expected_ascii: str
    explanation: str
    source: dict | None = None
    context: str | None = None


def load_examples(root):
    root = Path(root)
    data = json.loads((root / "data/fol/examples.json").read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != "1.0"
        or not isinstance(data.get("examples"), list)
        or not data["examples"]
    ):
        raise ValueError("Expected nonempty version 1.0 FOL examples")
    corpus = {s["id"]: s for s in load_corpus(root / CORPUS_PATH)["sentences"]}
    seen, examples = set(), []
    for row in data["examples"]:
        fields = {
            "id",
            "construction",
            "origin",
            "sentence_id",
            "text",
            "expected_ascii",
            "explanation",
        }
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("Unexpected FOL example fields")
        if any(
            not isinstance(row[k], str) or not row[k].strip()
            for k in fields - {"sentence_id"}
        ):
            raise ValueError("FOL example fields must contain nonempty text")
        if row["id"] in seen:
            raise ValueError("FOL example IDs must be unique")
        seen.add(row["id"])
        if row["origin"] == "authored" and row["sentence_id"] is None:
            examples.append(Example(**row))
        elif row["origin"] == "corpus" and isinstance(row["sentence_id"], str):
            sentence = corpus.get(row["sentence_id"])
            if (
                sentence is None
                or row["text"] != sentence["text"]
                or sentence["source"]["provenance"] != "quoted"
            ):
                raise ValueError(
                    "Corpus FOL examples must match their quoted source sentence exactly"
                )
            examples.append(
                Example(**row, source=sentence["source"], context=sentence["context"])
            )
        else:
            raise ValueError(
                "Authored and quoted example provenance must remain distinct"
            )
    return tuple(examples)
