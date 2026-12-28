"""Shared rule inputs, morphology helpers and structured grammar matches."""

from dataclasses import dataclass, replace

from ufleba_lens.lexicon.grammar import default_lexicon
from ufleba_lens.spelling.models import Diagnostic
from ufleba_lens.text import normalize, quoted_token_indices

NOMINAL_PARTS_OF_SPEECH = {"noun", "proper_noun", "pronoun", "numeral"}
_WEAK = {"source_form_of", "source_spelling_variant"}


@dataclass(frozen=True)
class RequiredEdit:
    token_index: int
    reason: str
    features: tuple[tuple[str, str], ...] = ()
    replacement: str | None = None


@dataclass(frozen=True)
class Match:
    token_index: int
    rule_id: str
    message: str
    replacements: tuple[str, ...]
    required_features: tuple[tuple[str, str], ...] = ()
    related_rules: tuple[str, ...] = ()
    conditions: tuple[RequiredEdit, ...] = ()


def nominal_cases(readings):
    if not readings or any(a.feature("case") is None for a in readings):
        return set()
    return {a.feature("case") for a in readings}


def validate_token_index(index, tokens):
    if type(index) is not int or not 0 <= index < len(tokens):
        raise ValueError("Syntax links must identify existing zero-based tokens")


def is_bare_reading(reading):
    return (
        reading.evidence not in _WEAK
        and not reading.feature("postposition")
        and not reading.feature("copula_person")
        and not reading.feature("clitic")
        and not any(
            m.kind == "clitic" for d in reading.decompositions for m in d.morphemes
        )
    )


class RuleContext:
    """Original tokens/readings and shared form generation for one rule pass."""

    def __init__(
        self,
        morphology,
        tokens,
        readings,
        *,
        lexicon=None,
        adjective_repairs=None,
        diagnostics=None,
    ):
        self.morphology = morphology
        self.tokens = tokens
        self.readings = readings
        self.words = [normalize(token.form) for token in tokens]
        self.quoted = quoted_token_indices(tokens)
        self.lexicon = lexicon or default_lexicon()
        self.adjective_repairs = adjective_repairs or {}
        self.diagnostics = diagnostics if diagnostics is not None else []

    def note(self, code, check, message, indices):
        indices = tuple(indices)
        if indices:
            self.diagnostics.append(
                Diagnostic(
                    code,
                    check,
                    message,
                    self.tokens[min(indices)].start,
                    self.tokens[max(indices)].end,
                )
            )

    def predicates(self, scope):
        """All finite candidates count; a modal is not discarded by spelling."""
        return tuple(
            (i, self.verb_readings(self.words[i]))
            for i in scope
            if any(
                a.feature("verb_form") == "finite"
                or a.feature("copula_person") is not None
                for a in self.readings[i]
            )
        )

    def verb_readings(self, word):
        values = tuple(
            a for a in self.morphology.verbs.analyze(word) if a.evidence not in _WEAK
        )
        # A duplicate imperative with unspecified screeve adds no case ambiguity
        # when the very same analysis is also explicitly attested in series II.
        anchored_imperatives = {
            replace(
                a,
                features=replace(a.features, screeve="unspecified", mood="imperative"),
            )
            for a in values
            if a.features.screeve in {"aorist", "optative"}
        }
        return tuple(a for a in values if a not in anchored_imperatives)

    def verb_forms(self, readings, person, number):
        forms = set()
        for a in readings:
            f = a.features
            if f.screeve == "unspecified":
                continue
            forms.update(
                self.morphology.verbs.generate(
                    a.lemma,
                    screeve=f.screeve,
                    person=person,
                    number=number,
                    object_person=f.object_person,
                    object_number=f.object_number,
                    source_citation=a.source_citation,
                )
            )
        return tuple(sorted(forms))

    def nominal_forms(self, readings, cases, *, modifier=False):
        words = set()
        for a in readings:
            if not is_bare_reading(a):
                continue
            number = "singular" if modifier else a.feature("number")
            if number is None:
                continue
            for case in cases:
                features = {"case": case, "number": number}
                if modifier:
                    features["usage"] = "attributive"
                words.update(
                    self.morphology.generate(a.lemma, a.part_of_speech, **features)
                )
        return tuple(sorted(words))
