"""Conservative FST-backed verb concepts for question planning, not answers."""

from functools import lru_cache

from ufleba_lens.text import normalize

_CONCEPTS = {
    "return": frozenset({"დაბრუნება", "ბრუნება"}),
    "replace": frozenset(
        {"შეცვლა", "ჩანაცვლება", "გამოცვლა", "გაცვლა", "გადაცვლა", "ცვლა"}
    ),
}
_WEAK = {"source_warning", "source_form_of", "source_spelling_variant"}


class QuestionLexicon:
    def __init__(self, morphology=None):
        self.morphology = morphology
        self._reading = lru_cache(maxsize=4096)(self._lookup)

    def _lookup(self, form):
        if self.morphology is None:
            return None, False
        values = [
            a for a in self.morphology.analyze_word(form) if a.evidence not in _WEAK
        ]
        verbs = [a for a in values if a.part_of_speech == "verb"]
        values = verbs or values
        concepts = [
            {name for name, lemmas in _CONCEPTS.items() if normalize(a.lemma) in lemmas}
            for a in values
        ]
        if (
            concepts
            and all(len(c) == 1 for c in concepts)
            and len(set.union(*concepts)) == 1
        ):
            return next(iter(concepts[0])), False
        # A known competing verb sense cannot be overridden by substring guessing.
        return None, bool(verbs)

    def matches(self, forms, concept, fallback):
        for form in forms:
            found, blocked = self._reading(normalize(form))
            if found == concept or (not blocked and fallback((form,))):
                return True
        return False
