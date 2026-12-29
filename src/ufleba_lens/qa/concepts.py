"""Shared Georgian word-family normalization for questions and source evidence."""

import json
import re
from functools import lru_cache

from ufleba_lens.paths import PROJECT_ROOT
from ufleba_lens.text import normalize, tokenize

_WEAK = {"source_warning", "source_form_of", "source_spelling_variant"}
GENERIC = frozenset(
    {
        "product",
        "purchase",
        "distance",
        "contract",
        "rights",
        "personal",
        "electronic",
        "receive",
        "deliver",
        "first",
        "anytime",
        "final",
        "commercial",
        "statutory",
        "duty",
        "conduct",
    }
)


class ConceptNormalizer:
    def __init__(self, morphology=None):
        self.morphology = morphology
        book = json.loads((PROJECT_ROOT / "data/qa/vocabulary.json").read_text())
        concepts = book.get("concepts")
        if (
            book.get("schema_version") != "1.0"
            or not isinstance(concepts, dict)
            or not concepts
        ):
            raise ValueError("Expected version 1.0 QA vocabulary")
        if any(
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z_]*", name)
            or not isinstance(stems, list)
            or not stems
            or any(
                not isinstance(w, str) or not w or any(c.isspace() for c in w)
                for w in stems
            )
            for name, stems in concepts.items()
        ):
            raise ValueError("QA concepts need named lists of nonempty word stems")
        self.vocabulary = {
            name: tuple(stems) for name, stems in book["concepts"].items()
        }
        self.phrases = {
            name: tuple(re.compile(p) for p in patterns)
            for name, patterns in book.get("phrase_concepts", {}).items()
        }
        self._lookup = lru_cache(maxsize=4096)(self._word)

    def _surface(self, word):
        return {
            name for name, stems in self.vocabulary.items() if word.startswith(stems)
        }

    def _word(self, word):
        result = self._surface(word)
        if self.morphology is not None:
            readings = [
                a for a in self.morphology.analyze_word(word) if a.evidence not in _WEAK
            ]
            candidates = [self._surface(normalize(a.lemma)) for a in readings]
            # Add only concepts shared by every usable reading. Literal word
            # families remain matching features, not a selected morphology parse.
            if candidates:
                result |= set.intersection(*candidates)
        return frozenset(result)

    def __call__(self, text):
        words = frozenset(
            c for t in tokenize(text) for c in self._lookup(normalize(t.form))
        )
        result = words | frozenset(
            name
            for name, patterns in self.phrases.items()
            if any(p.search(normalize(text)) for p in patterns)
        )
        # ნაკლები can denote "fewer" or plural defects. Quantity context
        # selects the comparative unless a separate damage cue is present.
        if {"quantity", "less"} <= result and not re.search(
            r"დაზიან|გატეხ|გაფუჭ|ნაკლიან", text
        ):
            result -= {"defect"}
        return result
