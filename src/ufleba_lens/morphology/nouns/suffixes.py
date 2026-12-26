"""Transparent suffix voting for noun entries with sparse inflection evidence.

Only source-supported or explicitly reviewed entries train this backoff model.
It chooses among structurally valid, source-compatible candidates and abstains
unless a suffix has enough examples and at least 95% class agreement. Predictions
are labelled inferred; they are never reported as observed grammatical forms.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable

from ufleba_lens.morphology.nouns.fst import NounEntry


class SuffixModel:
    def __init__(
        self,
        entries: Iterable[NounEntry],
        *,
        min_support: int = 8,
        min_agreement: float = 0.95,
    ):
        if min_support < 1 or not 0 < min_agreement <= 1:
            raise ValueError("Invalid suffix thresholds")
        self.min_support, self.min_agreement = min_support, min_agreement
        self.counts = defaultdict(Counter)
        training = {(entry.lemma, entry.inflection_class) for entry in entries}
        self.training_entries = len(training)
        for lemma, kind in training:
            for length in range(3, min(7, len(lemma)) + 1):
                self.counts[lemma[-length:]][kind] += 1

    def predict(
        self, lemma: str, candidates: Iterable[NounEntry]
    ) -> tuple[NounEntry | None, dict]:
        candidates = tuple(candidates)
        for length in range(min(7, len(lemma)), 2, -1):
            suffix = lemma[-length:]
            counts = self.counts.get(suffix, Counter())
            if not counts:
                continue
            # Lexical tie-breaking makes builds reproducible across hash seeds.
            kind, support = min(counts.items(), key=lambda item: (-item[1], item[0]))
            agreement = support / counts.total()
            if support < self.min_support or agreement < self.min_agreement:
                continue
            choices = [entry for entry in candidates if entry.inflection_class == kind]
            if kind == "consonant_syncopating":
                choices = [
                    entry
                    for entry in choices
                    if entry.alternate_stem == entry.stem[:-2] + entry.stem[-1]
                ]
            if len(choices) == 1:
                return choices[0], {
                    "suffix": suffix,
                    "support": support,
                    "agreement": round(agreement, 4),
                }
        return None, {}
