"""Search-only normalization; source quotations and corpus labels stay untouched.

Use an FST lemma only when all usable readings agree on it. Unknown words and
ambiguous lemmas retain their literal forms. No corpus annotation is consulted.
"""

from functools import lru_cache

from ufleba_lens.text import normalize, tokenize

# A small explicit search stop list, not a Georgian grammar. Keep negation,
# conditions, restrictive words and numbers: they can matter in legal queries.
_STOPWORDS = frozenset(
    {
        "და",
        "ან",
        "რომ",
        "არის",
        "იყო",
        "ეს",
        "ის",
        "ამ",
        "იმ",
        "ასევე",
        "რა",
        "ვინ",
        "როდის",
        "როგორ",
        "რომელი",
        "რამდენი",
        "შესახებ",
        "მიერ",
    }
)
_WEAK_EVIDENCE = {"source_form_of", "source_spelling_variant", "source_warning"}


class SearchTokenizer:
    def __init__(self, morphology=None):
        self.morphology = morphology
        self._term = lru_cache(maxsize=4096)(self._lookup)

    @property
    def mode(self):
        return (
            "fst_unambiguous_lemmas" if self.morphology is not None else "surface_forms"
        )

    def _lookup(self, form):
        if self.morphology is None or form.isdecimal():
            return form
        lemmas = {
            normalize(a.lemma)
            for a in self.morphology.analyze_word(form)
            if a.evidence not in _WEAK_EVIDENCE
        }
        return next(iter(lemmas)) if len(lemmas) == 1 else form

    def __call__(self, text):
        terms = []
        for token in tokenize(text):
            form = normalize(token.form)
            if form in _STOPWORDS or not any(c.isalnum() for c in form):
                continue
            term = self._term(form)
            if term not in _STOPWORDS:
                terms.append(term)
        return tuple(terms)
