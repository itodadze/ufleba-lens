"""Analyze → shared meaning → generate → check target meaning.

Round-trip consistency is an implementation guard, not independent translation
accuracy. Evaluation uses separately authored references and contrastive tests.
Unsupported input produces no guessed word-by-word translation.
"""

from dataclasses import dataclass

from ufleba_lens.text import normalize, tokenize
from ufleba_lens.translation.transfer import english, georgian
from ufleba_lens.translation.transfer.generation import generate
from ufleba_lens.translation.transfer.models import Ambiguous, Meaning, Unsupported


@dataclass(frozen=True)
class Translation:
    source: str
    source_language: str
    target_language: str
    status: str
    text: str | None = None
    meaning: Meaning | None = None
    reason: str | None = None

    def to_dict(self):
        return {
            "source": self.source,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "status": self.status,
            "translation": self.text,
            "meaning": self.meaning.to_dict() if self.meaning else None,
            "method": "controlled_semantic_transfer_with_noun_fst",
            "target_meaning_checked": self.status == "supported",
            "reason": self.reason,
            "note": "A bounded domain grammar, not a general translator. Normative must/may frames use a deontic reading. English articles use a canonical realization; only distinctions represented in the meaning structure are checked. Self-consistency is not proof of source interpretation or legal validity.",
        }


def parse(text, language):
    if not isinstance(text, str):
        raise TypeError("Translation input must be a string")
    if language not in {"ka", "en"}:
        raise ValueError("Supported source languages: ka, en")
    if len(text) > 1500:
        raise Unsupported("Use at most 1500 characters")
    forms = tuple(normalize(t.form) for t in tokenize(text))
    if forms and forms[-1] == ".":
        forms = forms[:-1]
    if not forms or len(forms) > 100 or any(f in {".", "?", "!"} for f in forms):
        raise Unsupported(
            "Use one complete declarative sentence with at most 100 tokens"
        )
    return (
        georgian.parse(forms) if language == "ka" else english.parse(forms)
    ).validate()


def translate(text, source_language="ka", target_language="en"):
    if not isinstance(text, str):
        raise TypeError("Translation input must be a string")
    if {source_language, target_language} != {"ka", "en"}:
        raise ValueError("Choose Georgian → English or English → Georgian")
    try:
        meaning = parse(text, source_language)
        target = generate(meaning, target_language)
        checked = parse(target, target_language)
        if checked != meaning:
            raise Unsupported(
                "Generated wording did not preserve all represented semantic fields"
            )
    except Unsupported as error:
        return Translation(
            text,
            source_language,
            target_language,
            "ambiguous" if isinstance(error, Ambiguous) else "unsupported",
            reason=str(error),
        )
    return Translation(
        text, source_language, target_language, "supported", target, meaning
    )
