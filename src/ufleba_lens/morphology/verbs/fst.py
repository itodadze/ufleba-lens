"""Finite-state Georgian verb analysis/generation from patterns and lexical forms.

Patterns place subject ვ after the preverb and share person/number endings.
Lexical paths retain irregular and inverted forms without fabricating a regular
paradigm. Unknown object agreement is unspecified, never interpreted as absent.
Source citations without a supported masdar mapping keep their own convention.

KATAG's second agreement slot identifies an object, not its direct/indirect role.
Only explicit reviewed rules may call that slot an indirect object. Imperative
is recorded as mood rather than an invented Georgian screeve. No corpus data is
read at runtime; the finite-state network operates in both directions.
"""

import csv
import gzip
import json
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pyfoma import FST

from ufleba_lens.morphology.models import Decomposition, Morpheme

SCREEVES = (
    "present",
    "imperfect",
    "present_subjunctive",
    "future",
    "conditional",
    "future_subjunctive",
    "aorist",
    "optative",
    "first_perfect",
    "pluperfect",
    "perfect_subjunctive",
    "unspecified",
)
NUMBERS = ("singular", "plural")
CONVENTIONS = ("verbal_noun", "source_citation")
CELLS = tuple((person, number) for number in NUMBERS for person in (1, 2, 3))
# Endings are ordered 1SG, 2SG, 3SG, 1PL, 2PL, 3PL. Stem includes any
# thematic material that stays constant in this screeve, not merely a root.
PATTERNS = {
    "v_s_en": ("", "", "ს", "თ", "თ", "ენ"),
    "v_s_an": ("", "", "ს", "თ", "თ", "ან"),
    "v_e_a_es": ("ე", "ე", "ა", "ეთ", "ეთ", "ეს"),
    "v_e_o_es": ("ე", "ე", "ო", "ეთ", "ეთ", "ეს"),
    "v_i_a_ian": ("ი", "ი", "ა", "ით", "ით", "იან"),
    "v_i_a_nen": ("ი", "ი", "ა", "ით", "ით", "ნენ"),
    "v_e_es_nen": ("ე", "ე", "ეს", "ეთ", "ეთ", "ნენ"),
    "v_o_os_on": ("ო", "ო", "ოს", "ოთ", "ოთ", "ონ"),
    "v_e_es_en": ("ე", "ე", "ეს", "ეთ", "ეთ", "ენ"),
    "v_i_a_es": ("ი", "ი", "ა", "ით", "ით", "ეს"),
}
PREVERBS = (
    "გადმო",
    "გადა",
    "გამო",
    "შემო",
    "ამო",
    "ჩამო",
    "წამო",
    "გა",
    "და",
    "მი",
    "მო",
    "შე",
    "ჩა",
    "წა",
    "ა",
    "",
)
_RANK = {
    "reviewed": 5,
    "source_supported": 4,
    "source_warning": 3,
    "rule_inferred": 2,
    "source_form_of": 1,
}


def _word(value: str, *, empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a string")
    value = unicodedata.normalize("NFC", value)
    if (not value and not empty) or any(c.isspace() for c in value):
        raise ValueError("Expected one nonempty lexical word")
    return value


@dataclass(frozen=True)
class VerbFeatures:
    screeve: str
    person: int | None
    number: str | None
    object_person: int | None = None
    object_number: str | None = None
    object_role: str = "unspecified"
    mood: str | None = None
    inverted: bool | None = None

    def __post_init__(self):
        if self.screeve not in SCREEVES:
            raise ValueError(f"Unknown screeve: {self.screeve}")
        for value in (self.person, self.object_person):
            if value is not None and (type(value) is not int or value not in (1, 2, 3)):
                raise ValueError("Agreement person must be 1, 2 or 3, or unspecified")
        for value in (self.number, self.object_number):
            if value is not None and value not in NUMBERS:
                raise ValueError("Invalid agreement number")
        if self.object_role not in {
            "unspecified",
            "object",
            "direct_object",
            "indirect_object",
        }:
            raise ValueError("Invalid object role")
        if (
            self.mood not in {None, "imperative"}
            or self.inverted is not None
            and type(self.inverted) is not bool
        ):
            raise ValueError("Invalid mood or inversion flag")


@dataclass(frozen=True)
class VerbAnalysis:
    lemma: str
    lemma_convention: str
    source_citation: str
    features: VerbFeatures
    evidence: str = field(default="source_supported", compare=False)
    lemma_evidence: str = field(default="source_supported", compare=False)

    @property
    def part_of_speech(self):
        return "verb"

    def __post_init__(self):
        for name in ("lemma", "source_citation"):
            object.__setattr__(self, name, _word(getattr(self, name)))
        if self.lemma_convention not in CONVENTIONS or not isinstance(
            self.features, VerbFeatures
        ):
            raise ValueError("Invalid verb analysis")


@dataclass(frozen=True)
class VerbForm:
    form: str
    analysis: VerbAnalysis

    def __post_init__(self):
        object.__setattr__(self, "form", _word(self.form))


@dataclass(frozen=True)
class VerbRule:
    lemma: str
    source_citation: str
    screeve: str
    preverb: str
    stem: str
    pattern: str
    lemma_convention: str = "verbal_noun"
    object_person: int | None = None
    object_number: str | None = None
    object_role: str = "unspecified"
    evidence: str = "rule_inferred"
    lemma_evidence: str = "source_supported"

    def __post_init__(self):
        for name in ("lemma", "source_citation", "stem"):
            object.__setattr__(self, name, _word(getattr(self, name)))
        object.__setattr__(self, "preverb", _word(self.preverb, empty=True))
        if self.pattern not in PATTERNS and self.pattern not in {
            "first_to_second_i",
            "first_to_second_e",
            "first_to_second_zero",
            "first_to_second_o",
            "to_first_i",
            "to_first_e",
            "to_first_o",
            "to_first_zero",
        }:
            raise ValueError(f"Unsupported verb pattern: {self.pattern}")
        if self.pattern.startswith("to_first_") and (
            self.object_person not in {None, 1}
            or self.object_number not in NUMBERS
            or self.object_role not in {"unspecified", "indirect_object"}
        ):
            raise ValueError(
                "First-object patterns require a first-person indirect object and explicit number"
            )
        if self.pattern.startswith("first_to_second_") and (
            self.object_person not in {None, 2}
            or self.object_role not in {"unspecified", "indirect_object"}
        ):
            raise ValueError(
                "Second-object patterns require a second-person indirect object"
            )
        VerbAnalysis(
            self.lemma,
            self.lemma_convention,
            self.source_citation,
            VerbFeatures(
                self.screeve,
                1,
                "singular",
                self.object_person,
                self.object_number,
                self.object_role,
            ),
        )


def rule_forms(rule: VerbRule) -> tuple[VerbForm, ...]:
    forms = []
    if rule.pattern.startswith("to_first_"):
        endings = {
            "to_first_i": ("ი", "ის", "ით", "იან"),
            "to_first_e": ("ე", "ა", "ეთ", "ეს"),
            "to_first_o": ("ო", "ოს", "ოთ", "ონ"),
            "to_first_zero": ("", "ს", "თ", "ენ"),
        }[rule.pattern]
        if rule.object_number not in NUMBERS:
            raise ValueError("First-object pattern needs an explicit object number")
        for (person, number), ending in zip(
            ((2, "singular"), (3, "singular"), (2, "plural"), (3, "plural")),
            endings,
            strict=True,
        ):
            analysis = VerbAnalysis(
                rule.lemma,
                rule.lemma_convention,
                rule.source_citation,
                VerbFeatures(
                    rule.screeve,
                    person,
                    number,
                    1,
                    rule.object_number,
                    "indirect_object",
                ),
                rule.evidence,
                rule.lemma_evidence,
            )
            forms.append(VerbForm(rule.preverb + rule.stem + ending, analysis))
    elif rule.pattern.startswith("first_to_second_"):
        ending = {
            "first_to_second_i": "ი",
            "first_to_second_e": "ე",
            "first_to_second_zero": "",
            "first_to_second_o": "ო",
        }[rule.pattern]
        for number in NUMBERS:
            for recipient_number in (
                (rule.object_number,) if rule.object_number else NUMBERS
            ):
                plural = number == "plural" or recipient_number == "plural"
                features = VerbFeatures(
                    rule.screeve, 1, number, 2, recipient_number, "indirect_object"
                )
                analysis = VerbAnalysis(
                    rule.lemma,
                    rule.lemma_convention,
                    rule.source_citation,
                    features,
                    rule.evidence,
                    rule.lemma_evidence,
                )
                forms.append(
                    VerbForm(
                        rule.preverb + rule.stem + ending + ("თ" if plural else ""),
                        analysis,
                    )
                )
    else:
        for (person, number), ending in zip(CELLS, PATTERNS[rule.pattern], strict=True):
            features = VerbFeatures(
                rule.screeve,
                person,
                number,
                rule.object_person,
                rule.object_number,
                rule.object_role,
            )
            analysis = VerbAnalysis(
                rule.lemma,
                rule.lemma_convention,
                rule.source_citation,
                features,
                rule.evidence,
                rule.lemma_evidence,
            )
            forms.append(
                VerbForm(
                    rule.preverb + ("ვ" if person == 1 else "") + rule.stem + ending,
                    analysis,
                )
            )
    return tuple(forms)


def fit_rules(forms: Iterable[VerbForm]) -> tuple[VerbRule, ...]:
    """Infer only patterns consistent with every observed cell and >=3 cells."""
    groups = defaultdict(lambda: defaultdict(set))
    for item in forms:
        a, f = item.analysis, item.analysis.features
        if f.inverted or f.mood or f.person is None or f.number is None:
            continue
        key = (
            a.lemma,
            a.source_citation,
            a.lemma_convention,
            f.screeve,
            f.object_person,
            f.object_number,
            f.object_role,
            a.lemma_evidence,
        )
        groups[key][(f.person, f.number)].add(item.form)
    fitted = []
    for key, observed in sorted(groups.items(), key=lambda item: str(item[0])):
        if (
            len(observed) < 3
            or not observed.get((1, "singular"))
            or not observed.get((2, "singular"))
        ):
            continue
        lemma, citation, convention, screeve, op, on, role, lemma_evidence = key
        candidates = []
        for second in sorted(observed[(2, "singular")]):
            for pattern, endings in PATTERNS.items():
                ending = endings[1]
                if ending and not second.endswith(ending):
                    continue
                base = second[: -len(ending)] if ending else second
                for preverb in PREVERBS:
                    if not base.startswith(preverb) or len(base) <= len(preverb):
                        continue
                    rule = VerbRule(
                        lemma,
                        citation,
                        screeve,
                        preverb,
                        base[len(preverb) :],
                        pattern,
                        convention,
                        op,
                        on,
                        role,
                        lemma_evidence=lemma_evidence,
                    )
                    predicted = {
                        (x.analysis.features.person, x.analysis.features.number): x.form
                        for x in rule_forms(rule)
                    }
                    if all(
                        words <= {predicted[cell]} for cell, words in observed.items()
                    ):
                        candidates.append(rule)
        # Prefer the most specific compatible preverb boundary. Equivalent
        # profiles are deduplicated by their whole six-cell realizations.
        signatures = set()
        for rule in sorted(
            candidates, key=lambda item: (-len(item.preverb), item.pattern)
        ):
            signature = tuple(x.form for x in rule_forms(rule))
            if signature not in signatures:
                signatures.add(signature)
                fitted.append(rule)
    return tuple(fitted)


def _rule_decomposition(rule, item):
    """Explain a rule realization without claiming to isolate every root morpheme.

    The stem is the stored screeve stem and may include version/thematic material.
    Composite endings remain composite; missing subject markers are not invented.
    """
    f = item.analysis.features
    parts = []
    if rule.preverb:
        parts.append(Morpheme(rule.preverb, "prefix", "preverb"))
    stem = rule.stem
    if rule.pattern.startswith("first_to_second_"):
        if stem.startswith("გ") and len(stem) > 1:
            parts.append(Morpheme("გ", "prefix", "second_person_indirect_object"))
            stem = stem[1:]
        ending = {
            "first_to_second_i": "ი",
            "first_to_second_e": "ე",
            "first_to_second_o": "ო",
            "first_to_second_zero": "",
        }[rule.pattern]
        parts.append(Morpheme(stem, "stem", "screeve_stem"))
        if ending:
            parts.append(Morpheme(ending, "suffix", "screeve_ending"))
        if f.number == "plural" or f.object_number == "plural":
            parts.append(Morpheme("თ", "suffix", "subject_or_object_plural"))
    elif rule.pattern.startswith("to_first_"):
        marker = "გვ" if f.object_number == "plural" else "მ"
        if stem.startswith(marker) and len(stem) > len(marker):
            parts.append(Morpheme(marker, "prefix", "first_person_indirect_object"))
            stem = stem[len(marker) :]
        parts.append(Morpheme(stem, "stem", "screeve_stem"))
        ending = item.form[len(rule.preverb + rule.stem) :]
        if ending:
            parts.append(Morpheme(ending, "suffix", "screeve_and_subject_agreement"))
    else:
        if f.person == 1:
            parts.append(Morpheme("ვ", "prefix", "first_person_subject"))
        parts.append(Morpheme(stem, "stem", "screeve_stem"))
        ending = PATTERNS[rule.pattern][CELLS.index((f.person, f.number))]
        if ending:
            parts.append(Morpheme(ending, "suffix", "screeve_and_subject_agreement"))
    result = Decomposition(tuple(parts), rule.pattern, rule.evidence)
    if result.surface != item.form:
        raise ValueError("Verb rule decomposition does not reproduce its form")
    return result


def _literal(value: str) -> str:
    return "".join("\\" + char for char in value)


class VerbFST:
    def __init__(self, forms: Iterable[VerbForm] = (), rules: Iterable[VerbRule] = ()):
        self.forms, self.rules = tuple(forms), tuple(rules)
        if not self.forms and not self.rules:
            raise ValueError("Empty verb inventory")
        grammar = defaultdict(list)
        self._readings = {}
        self._generation = defaultdict(set)
        self._decompositions = defaultdict(set)
        for rule in self.rules:
            for item in rule_forms(rule):
                self._decompositions[(item.form, item.analysis)].add(
                    _rule_decomposition(rule, item)
                )
        for i, item in enumerate(self.forms):
            key = f"f{i}"
            grammar["Start"].append(((_literal(key), _literal(item.form)), "#"))
            self._readings[key] = item.analysis
            self._generation[item.analysis.lemma].add((key, item.analysis))
        for i, rule in enumerate(self.rules):
            identifier = f"r{i}"
            if rule.pattern.startswith(("first_to_second_", "to_first_")):
                for j, item in enumerate(rule_forms(rule)):
                    key = f"{identifier}x{j}"
                    grammar["Start"].append(((_literal(key), _literal(item.form)), "#"))
                    self._readings[key] = item.analysis
                    self._generation[item.analysis.lemma].add((key, item.analysis))
                continue
            grammar["Start"].append(
                ((_literal(identifier), _literal(rule.preverb)), identifier)
            )
            for person in (1, 2, 3):
                state = f"{rule.pattern}:{person}"
                grammar[identifier].append(
                    (
                        (
                            f"+subject_person={person}",
                            _literal(("ვ" if person == 1 else "") + rule.stem),
                        ),
                        state,
                    )
                )
            for index, item in enumerate(rule_forms(rule)):
                person, number = (
                    item.analysis.features.person,
                    item.analysis.features.number,
                )
                key = identifier + f"+subject_person={person}+number={number}"
                self._readings[key] = item.analysis
                self._generation[item.analysis.lemma].add((key, item.analysis))
                edge = (
                    (f"+number={number}", _literal(PATTERNS[rule.pattern][index])),
                    "#",
                )
                state = f"{rule.pattern}:{person}"
                if edge not in grammar[state]:
                    grammar[state].append(edge)
        symbols = [f"+subject_person={p}" for p in (1, 2, 3)] + [
            f"+number={n}" for n in NUMBERS
        ]
        self._fst = (
            FST.rlg(dict(grammar), "Start", multichar_symbols=symbols)
            .epsilon_remove()
            .determinize()
            .minimize()
        )

    @classmethod
    def from_directory(cls, directory: str | Path):
        directory = Path(directory)
        forms = []
        with gzip.open(directory / "forms.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                analysis = VerbAnalysis(
                    row["lemma"],
                    row["lemma_convention"],
                    row["source_citation"],
                    VerbFeatures(**row["features"]),
                    row["evidence"],
                    row.get("lemma_evidence", "source_supported"),
                )
                forms.append(VerbForm(row["form"], analysis))
        with (directory / "rules.csv").open(encoding="utf-8", newline="") as stream:
            rules = []
            for row in csv.DictReader(stream):
                for name in ("object_person",):
                    row[name] = int(row[name]) if row[name] else None
                row["object_number"] = row["object_number"] or None
                rules.append(VerbRule(**row))
        return cls(forms, rules)

    def analyze(
        self, form: str, *, person: int | None = None, number: str | None = None
    ) -> tuple[VerbAnalysis, ...]:
        form = _word(form, empty=True)
        VerbFeatures("unspecified", person, number)
        selected = {}
        for key in self._fst.analyze(form):
            analysis = self._readings[key]
            f = analysis.features
            if (
                person is not None
                and f.person not in {None, person}
                or number is not None
                and f.number not in {None, number}
            ):
                continue
            previous = selected.get(analysis)
            if previous is None or _RANK.get(analysis.evidence, 0) > _RANK.get(
                previous.evidence, 0
            ):
                selected[analysis] = analysis
        return tuple(
            sorted(
                selected.values(),
                key=lambda a: (
                    a.lemma,
                    a.lemma_convention,
                    a.source_citation,
                    str(asdict(a.features)),
                ),
            )
        )

    def decompose(self, form: str, reading: VerbAnalysis) -> tuple[Decomposition, ...]:
        """Return supported rule paths; isolated/irregular lexical forms stay opaque."""
        form = _word(form, empty=True)
        return tuple(sorted(self._decompositions.get((form, reading), ()), key=repr))

    def generate(
        self,
        lemma: str,
        *,
        screeve: str,
        person: int,
        number: str,
        object_person: int | None = None,
        object_number: str | None = None,
        lemma_convention: str | None = None,
        source_citation: str | None = None,
        include_source_variants: bool = False,
    ) -> tuple[str, ...]:
        lemma = _word(lemma, empty=True)
        if type(person) is not int or person not in (1, 2, 3) or number not in NUMBERS:
            raise ValueError(
                "Generation requires an explicit subject person and number"
            )
        VerbFeatures(screeve, person, number, object_person, object_number)
        if lemma_convention is not None and lemma_convention not in CONVENTIONS:
            raise ValueError("Invalid lemma convention")
        outputs = set()
        candidates = []
        for key, analysis in self._generation.get(lemma, ()):
            f = analysis.features
            if (f.screeve, f.person, f.number) != (screeve, person, number):
                continue
            if object_person is not None and f.object_person != object_person:
                continue
            if object_number is not None and f.object_number != object_number:
                continue
            if (
                lemma_convention is not None
                and analysis.lemma_convention != lemma_convention
            ):
                continue
            if (
                source_citation is not None
                and analysis.source_citation != source_citation
            ):
                continue
            candidates.append((key, analysis))
        rank = max((_RANK.get(a.evidence, 0) for _, a in candidates), default=0)
        for key, analysis in candidates:
            if include_source_variants or _RANK.get(analysis.evidence, 0) == rank:
                outputs.update(self._fst.generate(key))
        return tuple(sorted(outputs))
