"""Bounded contextual selection over actual FST readings, without corpus labels.

Search only distinctions used by the construction rules. A complete graph must
cover every token and agree across all successful readings. Morphological
features not resolved by those constraints remain alternatives in the trace.
"""

from dataclasses import dataclass, replace
from itertools import product
from math import prod

from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.semantics.analyzer import analyze_words
from ufleba_lens.semantics.context import inspect_context
from ufleba_lens.semantics.input import Word
from ufleba_lens.semantics.models import Analysis
from ufleba_lens.text import normalize, tokenize

_WEAK_EVIDENCE = {"source_form_of", "source_spelling_variant"}
_CASE_BEARING = {"noun", "proper_noun", "pronoun"}


@dataclass(frozen=True)
class TokenReadings:
    id: int
    form: str
    start: int
    end: int
    analyses: tuple[MorphAnalysis, ...]
    compatible: tuple[int, ...] = ()

    def to_dict(self):
        return {
            "id": self.id,
            "form": self.form,
            "start": self.start,
            "end": self.end,
            "analyses": [a.to_dict() for a in self.analyses],
            "compatible_indices": self.compatible,
            "selection": (
                "selected"
                if len(self.compatible) == 1
                else "alternatives_remain"
                if self.compatible
                else "unresolved"
            ),
        }


@dataclass(frozen=True)
class RawAnalysis:
    analysis: Analysis
    morphology: tuple[TokenReadings, ...]
    combinations: int
    checked: int
    complete: bool

    def to_dict(self):
        return {
            **self.analysis.to_dict(),
            "morphology": [t.to_dict() for t in self.morphology],
            "context": inspect_context([t.to_dict() for t in self.morphology]),
            "selection": {
                "method": "construction_constraint_consensus",
                "combinations": self.combinations,
                "checked": self.checked,
                "search_complete": self.complete,
                "note": "Only readings compatible with a unique complete graph are marked. Unused morphological features may remain unresolved; graph support does not certify grammaticality.",
            },
        }


def _word(identifier, form, reading):
    """Project only structural features consumed by the current syntax rules."""
    return Word(
        identifier,
        form,
        reading.lemma,
        reading.part_of_speech,
        reading.feature("case") if reading.part_of_speech in _CASE_BEARING else None,
        tuple(dict.fromkeys((reading.lemma, *(c.lemma for c in reading.components)))),
        reading.feature("verb_form") == "finite"
        or reading.feature("copula_person") is not None,
        reading.feature("postposition") is not None,
        reading.feature("screeve") or reading.feature("copula_screeve"),
        reading.feature("person") or reading.feature("copula_person"),
    )


def _signature(analysis):
    return (
        analysis.rule,
        frozenset(analysis.dependencies),
        frozenset(analysis.nodes),
        frozenset(analysis.edges),
        frozenset((d.tokens, d.interpretation) for d in analysis.decisions),
    )


def _copulas_fit(analysis, words):
    """A bound copula must head a predicate, not an argument or relative marker."""
    relations = {d.dependent: d.relation for d in analysis.dependencies}
    return all(
        relations[w.id] in {"root", "ccomp", "xcomp", "advcl", "acl", "acl:relcl"}
        for w in words
        if w.finite and "ყოფნა" in w.lemmas and w.lemma != "ყოფნა"
    )


def analyze_text(text, morphology, *, max_combinations=20_000, max_tokens=80):
    """Infer one supported construction from free text; return an auditable trace.

    Limits bound work, not confidence. No graph is returned after a truncated
    search, on an unknown word, or when complete readings disagree in meaning.
    """
    if not isinstance(text, str):
        raise TypeError("Sentence text must be a string")
    if type(max_combinations) is not int or max_combinations < 1:
        raise ValueError("max_combinations must be a positive integer")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    tokens = tokenize(text)
    forms = tuple(t.form for t in tokens)

    def unresolved(
        status, note, readings=(), combinations=0, checked=0, complete=False
    ):
        return RawAnalysis(
            Analysis(
                text, forms, status, notes=(note,), input_mode="automatic_fst"
            ).validate(),
            tuple(readings),
            combinations,
            checked,
            complete,
        )

    if not tokens or len(tokens) > max_tokens:
        return unresolved(
            "unsupported", f"Enter one sentence containing 1–{max_tokens} tokens."
        )
    readings, choices = [], []
    cache = {}
    for i, token in enumerate(tokens, 1):
        lookup = normalize(token.form)
        if lookup not in cache:
            cache[lookup] = tuple(morphology.analyze_word(lookup))
        candidates = cache[lookup]
        readings.append(
            TokenReadings(i, token.form, token.start, token.end, candidates)
        )
        grouped = {}
        for index, candidate in enumerate(candidates):
            if candidate.evidence not in _WEAK_EVIDENCE:
                grouped.setdefault(_word(i, token.form, candidate), []).append(index)
        choices.append(grouped)
    unknown = [t.form for t, c in zip(readings, choices, strict=False) if not c]
    if unknown:
        return unresolved(
            "unsupported", "No usable FST reading: " + ", ".join(unknown), readings
        )
    combinations = prod(map(len, choices))
    if combinations > max_combinations:
        return unresolved(
            "ambiguous",
            f"{combinations} structural combinations exceed the search limit ({max_combinations}); no readings were guessed.",
            readings,
            combinations,
        )
    graph, signature = None, None
    compatible = [set() for _ in tokens]
    for checked, words in enumerate(product(*choices), 1):
        candidate = analyze_words(text, words)
        if candidate.status != "supported" or not _copulas_fit(candidate, words):
            continue
        current = _signature(candidate)
        if signature is not None and current != signature:
            return unresolved(
                "ambiguous",
                "Complete FST readings produce competing meaning graphs.",
                readings,
                combinations,
                checked,
            )
        graph, signature = candidate, current
        for accepted, options, word in zip(compatible, choices, words, strict=False):
            accepted.update(options[word])
    if graph is None:
        return unresolved(
            "unsupported",
            "FST readings found, but no complete supported construction. The parser supports a limited set of patterns.",
            readings,
            combinations,
            combinations,
            True,
        )
    graph = replace(
        graph,
        input_mode="automatic_fst",
        notes=(
            "FST readings selected by complete construction constraints; compatible alternatives remain in the morphology trace.",
            *graph.notes,
        ),
    )
    return RawAnalysis(
        graph,
        tuple(
            replace(t, compatible=tuple(sorted(c)))
            for t, c in zip(readings, compatible, strict=False)
        ),
        combinations,
        combinations,
        True,
    )
