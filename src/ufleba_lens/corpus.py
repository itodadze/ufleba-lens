"""Read and validate the version 1.0 annotated corpus without changing its data.

Validation checks structure and text alignment, not linguistic correctness.
"""

import json
import unicodedata
from collections.abc import Collection
from datetime import date
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit

_PARTS_OF_SPEECH = {
    "adjective",  # ზედსართავი სახელი
    "adposition",  # თანდებული
    "adverb",  # ზმნიზედა
    "auxiliary_verb",  # მეშველი ზმნა
    "coordinating_conjunction",  # მაერთებელი კავშირი
    "determiner",  # დეტერმინატორი (განმსაზღვრელი სიტყვა)
    "interjection",  # შორისდებული
    "noun",  # არსებითი სახელი
    "numeral",  # რიცხვითი სახელი
    "particle",  # ნაწილაკი
    "pronoun",  # ნაცვალსახელი
    "proper_noun",  # საკუთარი სახელი
    "punctuation",  # სასვენი ნიშანი
    "subordinating_conjunction",  # მაქვემდებარებელი კავშირი
    "symbol",  # სიმბოლო
    "verb",  # ზმნა
    "other",  # სხვა
}
_NUMBERS = {
    "singular",  # მხოლობითი რიცხვი
    "plural",  # მრავლობითი რიცხვი
}
_FEATURE_VALUES = {
    "case": {  # ბრუნვა
        "nominative",  # სახელობითი
        "ergative",  # მოთხრობითი
        "dative",  # მიცემითი
        "genitive",  # ნათესაობითი
        "instrumental",  # მოქმედებითი
        "adverbial",  # ვითარებითი
        "vocative",  # წოდებითი
    },
    "number": _NUMBERS,  # რიცხვი
    "indirect_object_number": _NUMBERS,  # ირიბი ობიექტის რიცხვი
    "verb_form": {  # ზმნური ფორმა
        "finite",  # პირიანი ზმნური ფორმა
        "participle",  # მიმღეობა
        "verbal_noun",  # საწყისი (მასდარი)
    },
    "screeve": {  # მწკრივი
        "present",  # აწმყო
        "future",  # მყოფადი
        "aorist",  # წყვეტილი
        "first_perfect",  # I თურმეობითი
        "optative",  # II კავშირებითი
    },
}
_PERSON_FEATURES = {
    "person",  # გრამატიკული პირი
    "indirect_object_person",  # ირიბი ობიექტის პირი
}


class CorpusError(ValueError):
    """An unreadable corpus or invalid annotation, with its location."""


def load_corpus(path: str | Path) -> dict[str, Any]:
    """Load UTF-8 JSON and validate it; raise CorpusError on input failures."""
    path = Path(path)
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_keys,
            parse_constant=_reject_constant,
        )
        validate_corpus(data)
    except (OSError, UnicodeError, ValueError) as exc:
        raise CorpusError(f"{path}: {exc}") from exc
    return data


def validate_corpus(data: Any) -> None:
    """Validate an in-memory corpus; errors use zero-based JSON array paths."""
    root = _object(data, "$", {"schema_version", "annotation_conventions", "sentences"})
    _choice(root["schema_version"], {"1.0"}, "$.schema_version")
    conventions = _object(
        root["annotation_conventions"],
        "$.annotation_conventions",
        {"features", "person_and_number", "lemmas", "participles"},
    )
    for key, value in conventions.items():
        _text(value, f"$.annotation_conventions.{key}")

    ids: set[str] = set()
    texts: set[str] = set()
    for index, value in enumerate(_list(root["sentences"], "$.sentences")):
        location = f"$.sentences[{index}]"
        sentence = _sentence(value, location)
        if sentence["id"] in ids:
            _fail(f"{location}.id", "duplicate sentence ID")
        ids.add(sentence["id"])
        normalized = " ".join(sentence["text"].casefold().split())
        if normalized in texts:
            _fail(f"{location}.text", "duplicate sentence text")
        texts.add(normalized)


def _sentence(value: Any, path: str) -> dict[str, Any]:
    sentence = _object(
        value, path, {"id", "text", "genre", "modality", "source", "context", "tokens"}
    )
    _text(sentence["id"], f"{path}.id", single_word=True)
    text = _text(sentence["text"], f"{path}.text")
    if unicodedata.normalize("NFC", text) != text:
        _fail(f"{path}.text", "must use NFC Unicode normalization")
    if not any(
        c.isalpha() and unicodedata.name(c, "").startswith("GEORGIAN") for c in text
    ):
        _fail(f"{path}.text", "must contain Georgian letters")
    _choice(
        sentence["genre"],
        {"legal", "informative", "scientific", "conversational"},
        f"{path}.genre",
    )
    _choice(sentence["modality"], {"written", "spoken_transcript"}, f"{path}.modality")
    _source(sentence["source"], f"{path}.source")
    _text(sentence["context"], f"{path}.context")

    cursor = 0
    for index, token in enumerate(_list(sentence["tokens"], f"{path}.tokens")):
        location = f"{path}.tokens[{index}]"
        form = _token(token, index + 1, location)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(form, cursor):
            _fail(
                f"{location}.form",
                f"does not match sentence text at character {cursor}",
            )
        cursor += len(form)
    if text[cursor:].strip():
        _fail(f"{path}.tokens", f"unannotated text remains at character {cursor}")
    return sentence


def _source(value: Any, path: str) -> None:
    source = _object(
        value, path, {"url", "location", "provenance", "license", "collected_on"}
    )
    provenance = _choice(
        source["provenance"],
        {"quoted", "adapted", "authored", "assistant_authored_draft"},
        f"{path}.provenance",
    )
    if source["url"] is None:
        if provenance in {"quoted", "adapted"}:
            _fail(f"{path}.url", "is required for quoted or adapted text")
    else:
        _url(source["url"], f"{path}.url")
    _text(source["location"], f"{path}.location")
    if source["license"] is not None:
        _text(source["license"], f"{path}.license")
    collected = _text(source["collected_on"], f"{path}.collected_on")
    try:
        parsed = date.fromisoformat(collected)
    except ValueError:
        _fail(f"{path}.collected_on", "must be a valid YYYY-MM-DD date")
    if parsed.isoformat() != collected:
        _fail(f"{path}.collected_on", "must use YYYY-MM-DD")


def _token(value: Any, expected_id: int, path: str) -> str:
    token = _object(value, path, {"id", "form", "components"})
    _id(token["id"], expected_id, f"{path}.id")
    form = _text(token["form"], f"{path}.form", single_word=True)
    parts = []
    for index, component in enumerate(_list(token["components"], f"{path}.components")):
        parts.append(_component(component, index + 1, f"{path}.components[{index}]"))
    if "".join(parts) != form:
        _fail(
            f"{path}.components", "component forms must reconstruct the token exactly"
        )
    return form


def _component(value: Any, expected_id: int, path: str) -> str:
    component = _object(
        value, path, {"id", "form", "lemma", "part_of_speech", "features", "review"}
    )
    _id(component["id"], expected_id, f"{path}.id")
    form = _text(component["form"], f"{path}.form", single_word=True)
    lemma = _text(component["lemma"], f"{path}.lemma", single_word=True)
    part_of_speech = _choice(
        component["part_of_speech"], _PARTS_OF_SPEECH, f"{path}.part_of_speech"
    )
    if lemma in {"?", "_"} and part_of_speech not in {"punctuation", "symbol"}:
        _fail(f"{path}.lemma", "must supply a lemma, not a placeholder")
    _features(component["features"], f"{path}.features")
    review = _object(
        component["review"], f"{path}.review", {"status", "note", "references"}
    )
    _choice(
        review["status"],
        {"draft", "reviewed", "context_checked", "rule_checked"},
        f"{path}.review.status",
    )
    _text(review["note"], f"{path}.review.note")
    for index, reference in enumerate(
        _list(review["references"], f"{path}.review.references")
    ):
        _url(reference, f"{path}.review.references[{index}]")
    return form


def _features(value: Any, path: str) -> None:
    features = _object(
        value, path, set(), optional=set(_FEATURE_VALUES) | _PERSON_FEATURES
    )
    for key, feature in features.items():
        if key in _PERSON_FEATURES:
            if type(feature) is not int or feature not in {1, 2, 3}:
                _fail(f"{path}.{key}", "must be an integer person: 1, 2, or 3")
        else:
            _choice(feature, _FEATURE_VALUES[key], f"{path}.{key}")
    if ("indirect_object_person" in features) != ("indirect_object_number" in features):
        _fail(
            path,
            "indirect_object_person and indirect_object_number must appear together",
        )
    if "screeve" in features and features.get("verb_form") != "finite":
        _fail(f"{path}.screeve", "requires verb_form=finite")


def _object(
    value: Any,
    path: str,
    required: Collection[str],
    *,
    optional: Collection[str] = (),
) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        _fail(path, "must be an object with string keys")
    required = set(required)
    missing = required - value.keys()
    if missing:
        _fail(path, f"missing fields: {', '.join(sorted(missing))}")
    unknown = value.keys() - required - set(optional)
    if unknown:
        _fail(path, f"unknown fields: {', '.join(sorted(unknown))}")
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        _fail(path, "must be a nonempty list")
    return value


def _text(value: Any, path: str, *, single_word: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a nonblank string")
    if single_word and any(c.isspace() for c in value):
        _fail(path, "must not contain whitespace")
    return value


def _choice(value: Any, choices: Collection[str], path: str) -> str:
    _text(value, path)
    if value not in choices:
        _fail(path, f"must be one of: {', '.join(sorted(choices))}")
    return value


def _id(value: Any, expected: int, path: str) -> None:
    if type(value) is not int or value != expected:
        _fail(path, f"must be the consecutive integer ID {expected}")


def _url(value: Any, path: str) -> None:
    text = _text(value, path, single_word=True)
    try:
        parsed = urlsplit(text)
    except ValueError:
        _fail(path, "must be an HTTP(S) URL")
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        _fail(path, "must be an HTTP(S) URL")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CorpusError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise CorpusError(f"invalid JSON constant: {value}")


def _fail(path: str, message: str) -> NoReturn:
    raise CorpusError(f"{path}: {message}")
