"""Explicit adapter for reviewed morphology, independent of reference answers."""

from dataclasses import dataclass

from ufleba_lens.text import normalize


@dataclass(frozen=True)
class Word:
    id: int
    form: str
    lemma: str
    pos: str
    case: str | None
    lemmas: tuple[str, ...]
    finite: bool
    bound_postposition: bool
    screeve: str | None = None
    person: int | None = None

    @property
    def normalized_form(self):
        return normalize(self.form)


def annotated_words(sentence):
    text = sentence["text"]
    tokens = sentence["tokens"]
    # Reviewed token boundaries include legal citations and compound forms that
    # intentionally differ from the free-text tokenizer. Preserve those IDs.
    cursor = 0
    for token in tokens:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(token["form"], cursor):
            raise ValueError("Reviewed tokens must align with the sentence text")
        cursor += len(token["form"])
    if text[cursor:].strip():
        raise ValueError("Reviewed tokens must align with the sentence text")
    words = []
    for i, token in enumerate(tokens, 1):
        if type(token["id"]) is not int or token["id"] != i or not token["components"]:
            raise ValueError("Reviewed tokens need consecutive IDs and components")
        parts = token["components"]
        if "".join(c["form"] for c in parts) != token["form"]:
            raise ValueError("Reviewed components must reconstruct the surface token")
        head = parts[0]
        finite = [c for c in parts if c["features"].get("verb_form") == "finite"]
        words.append(
            Word(
                i,
                token["form"],
                head["lemma"],
                head["part_of_speech"],
                head["features"].get("case"),
                tuple(c["lemma"] for c in parts),
                any(c["features"].get("verb_form") == "finite" for c in parts),
                any(c["part_of_speech"] == "adposition" for c in parts[1:]),
                finite[0]["features"].get("screeve") if finite else None,
                finite[0]["features"].get("person") if finite else None,
            )
        )
    return tuple(words)
