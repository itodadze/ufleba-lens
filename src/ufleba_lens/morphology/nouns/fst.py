"""Bidirectional Georgian noun FST compiled from reviewed stems and shared rules.

    nouns = NounFST.from_csv("data/fst/expanded/nouns.csv")
    nouns.generate("ნივთი", case="genitive", number="singular")  # ("ნივთის",)
    nouns.analyze("ფოტოს")  # dative and genitive singular

The lexical tape uses lemma+noun+number+case, with full English feature names.
PyFoma compiles a right-linear grammar: lexical stem paths join shared class
paths for endings. Analysis traverses this same transducer in reverse; neither
direction reads corpus annotations or a precomputed word-form dictionary.

Scope: fifteen common-noun patterns, seven cases, modern -ებ plural, stable
vowel loans, source-evidenced irregular stems, plural-only nouns and abbreviations.
Optional lexical variants add exact forms for specified case/number cells.
Emphatic forms and literary -ნი/-ნო and genitive -თა plurals are supported;
historical -თა case syncretism, clitics and attached postpositions are separate.
Unknown words return no results; noun_lexicon assigns classes using source forms
and explicitly labelled productive-rule inference. Extended spellings are always
analyzed; generate(include_extensions=True) also emits emphatic/literary forms.

Grammar reference: https://georgian.se/kartuli/GeoGrammar/01Nouns/Nouns.html
PyFoma: https://mhulden.github.io/pyfoma/pyfoma.html
"""

import csv
import json
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pyfoma import FST

from ufleba_lens.morphology.models import Decomposition, Morpheme

CASES = (
    "nominative",  # სახელობითი
    "ergative",  # მოთხრობითი
    "dative",  # მიცემითი
    "genitive",  # ნათესაობითი
    "instrumental",  # მოქმედებითი
    "adverbial",  # ვითარებითი
    "vocative",  # წოდებითი
)
NUMBERS = ("singular", "plural")
_CLASSES = {
    "consonant_stable",
    "consonant_syncopating",
    "consonant_alternating",
    "vowel_a_truncating",
    "vowel_a_syncopating_truncating",
    "vowel_e_truncating",
    "vowel_o_stable",
    "vowel_o_truncating",
    "vowel_u_stable",
    "vowel_i_truncating_plural",
    "vowel_a_stable_singular",
    "vowel_e_stable",
    "vowel_e_syncopating_truncating",
    "plural_only",
    "foreign_abbreviation",
}
_CONSONANT_ENDINGS = dict(
    zip(CASES, ("ი", "მა", "ს", "ის", "ით", "ად", "ო"), strict=False)
)
_VOWEL_ENDINGS = dict(zip(CASES, ("", "მ", "ს", "ის", "ით", "დ", "ვ"), strict=False))
_SYNCOPE_CASES = {"genitive", "instrumental", "adverbial"}
_TRUNCATION_CASES = {"genitive", "instrumental"}


def _validate_features(case: str, number: str) -> None:
    if case not in CASES:
        raise ValueError(f"Unsupported case: {case!r}; expected one of {CASES}")
    if number not in NUMBERS:
        raise ValueError(f"Unsupported number: {number!r}; expected one of {NUMBERS}")


def _normalize(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a string")
    return unicodedata.normalize("NFC", value)


def _word(value: str, field: str) -> str:
    value = _normalize(value)
    if not value or "+" in value or any(c.isspace() for c in value):
        raise ValueError(f"{field} must be a nonempty word without spaces or +")
    return value


def _is_syncopated(stem: str, alternate: str) -> bool:
    return any(
        stem[:i] + stem[i + 1 :] == alternate
        for i, vowel in enumerate(stem)
        if vowel in "აეო"
    )


@dataclass(frozen=True)
class NounVariant:
    """An additional lexical spelling for exactly one case/number cell."""

    case: str
    number: str
    form: str

    def __post_init__(self) -> None:
        _validate_features(self.case, self.number)
        object.__setattr__(self, "form", _word(self.form, "variant form"))


@dataclass(frozen=True)
class NounEntry:
    """A reviewed lexical entry; alternate-stem use is controlled by its class."""

    lemma: str
    stem: str
    alternate_stem: str
    inflection_class: str
    variants: tuple[NounVariant, ...] = ()
    evidence: str = field(default="unspecified", compare=False)

    def __post_init__(self) -> None:
        for name in ("lemma", "stem", "alternate_stem"):
            object.__setattr__(self, name, _word(getattr(self, name), name))
        variants = tuple(self.variants)
        if any(not isinstance(variant, NounVariant) for variant in variants):
            raise TypeError("variants must contain NounVariant values")
        if len(set(variants)) != len(variants):
            raise ValueError("Duplicate lexical variants")
        object.__setattr__(self, "variants", variants)
        if self.inflection_class not in _CLASSES:
            raise ValueError(f"Unsupported inflection class: {self.inflection_class!r}")
        if self.inflection_class == "plural_only":
            if (
                not self.lemma.endswith("ები")
                or self.stem != self.lemma[:-3]
                or self.alternate_stem != self.stem
            ):
                raise ValueError("Plural-only entries need lemma=stem+ები")
        elif self.inflection_class == "foreign_abbreviation":
            if (
                not self.lemma.isascii()
                or not self.lemma.isalnum()
                or self.stem != self.lemma
                or self.alternate_stem != self.stem
            ):
                raise ValueError("Abbreviations need an ASCII alphanumeric stem")
        elif self.inflection_class.startswith("consonant_"):
            if self.lemma != self.stem + "ი" or self.stem[-1] in "აეიოუ":
                raise ValueError(
                    "Consonant entries need a consonant stem and lemma=stem+ი"
                )
            if self.inflection_class == "consonant_syncopating":
                if not _is_syncopated(self.stem, self.alternate_stem):
                    raise ValueError("This syncope class removes one internal ა/ე/ო")
            elif self.inflection_class == "consonant_alternating":
                if (
                    self.alternate_stem == self.stem
                    or self.alternate_stem[-1] in "აეიოუ"
                    or self.alternate_stem[0] != self.stem[0]
                ):
                    raise ValueError(
                        "Alternating stems need a distinct related consonant stem"
                    )
            elif self.alternate_stem != self.stem:
                raise ValueError("Stable entries must have identical stems")
        else:
            vowel = {
                "vowel_a_truncating": "ა",
                "vowel_a_syncopating_truncating": "ა",
                "vowel_e_truncating": "ე",
                "vowel_o_stable": "ო",
                "vowel_o_truncating": "ო",
                "vowel_u_stable": "უ",
                "vowel_i_truncating_plural": "ი",
                "vowel_a_stable_singular": "ა",
                "vowel_e_stable": "ე",
                "vowel_e_syncopating_truncating": "ე",
            }[self.inflection_class]
            if self.lemma != self.stem or not self.stem.endswith(vowel):
                raise ValueError("Vowel entry stems do not match the declared class")
            if self.inflection_class in {
                "vowel_a_syncopating_truncating",
                "vowel_e_syncopating_truncating",
            }:
                if not _is_syncopated(self.stem[:-1], self.alternate_stem):
                    raise ValueError(
                        "Combined class needs final -ა loss and internal syncope"
                    )
            else:
                alternate = (
                    self.stem
                    if self.inflection_class
                    in {"vowel_o_stable", "vowel_u_stable", "vowel_e_stable"}
                    else self.stem[:-1]
                )
                if self.alternate_stem != alternate:
                    raise ValueError(
                        "Vowel entry stems do not match the declared class"
                    )

    @classmethod
    def from_row(cls, row: Mapping[str, str]) -> "NounEntry":
        """Load required lexical fields and an optional JSON variants column."""
        try:
            payload = json.loads(row.get("variants") or "[]")
            if not isinstance(payload, list) or any(
                not isinstance(item, dict) for item in payload
            ):
                raise ValueError("variants must be a JSON list of objects")
            variants = tuple(NounVariant(**item) for item in payload)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid lexical variants: {error}") from error
        return cls(
            **{
                key: row[key]
                for key in ("lemma", "stem", "alternate_stem", "inflection_class")
            },
            variants=variants,
            evidence={
                "accept": "manual_review",
                "accept_variant": "source_spelling_variant",
            }.get(row.get("decision"), row.get("decision") or "unspecified"),
        )

    def to_row(self) -> dict[str, str]:
        """Serialize variants as JSON rather than Python tuple/dictionary reprs."""
        row = {
            key: getattr(self, key)
            for key in ("lemma", "stem", "alternate_stem", "inflection_class")
        }
        row["variants"] = (
            json.dumps(
                [asdict(item) for item in self.variants],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if self.variants
            else ""
        )
        return row


@dataclass(frozen=True, order=True)
class NounAnalysis:
    """One possible noun reading; sentence context is deliberately not inferred."""

    lemma: str
    case: str
    number: str
    evidence: str = field(default="unspecified", compare=False)

    @property
    def part_of_speech(self) -> str:
        return "noun"


def _stem_variant(inflection_class: str, number: str, case: str) -> str:
    """Select a reviewed allomorph; never predict a stem by stripping input words."""
    if inflection_class in {
        "consonant_syncopating",
        "consonant_alternating",
        "vowel_a_syncopating_truncating",
        "vowel_e_syncopating_truncating",
    }:
        changed = number == "plural" or case in _SYNCOPE_CASES
    elif inflection_class == "vowel_a_truncating":
        changed = number == "plural" or case in _TRUNCATION_CASES
    elif inflection_class in {"vowel_e_truncating", "vowel_o_truncating"}:
        changed = number == "singular" and case in _TRUNCATION_CASES
    elif inflection_class in {"vowel_i_truncating_plural", "vowel_a_stable_singular"}:
        changed = number == "plural"
    else:
        changed = False
    return "alternate_stem" if changed else "stem"


def _endings(inflection_class: str, number: str, case: str) -> tuple[str, ...]:
    if inflection_class == "foreign_abbreviation":
        return (
            ("-ებ" + _CONSONANT_ENDINGS[case],)
            if number == "plural"
            else (
                {
                    "nominative": "",
                    **{
                        c: "-" + ending
                        for c, ending in _CONSONANT_ENDINGS.items()
                        if c != "nominative"
                    },
                }[case],
            )
        )
    if number == "plural":
        return ("ებ" + _CONSONANT_ENDINGS[case],)
    if inflection_class.startswith("consonant_"):
        return (_CONSONANT_ENDINGS[case],)
    if (
        inflection_class
        in {"vowel_a_syncopating_truncating", "vowel_e_syncopating_truncating"}
        and case == "adverbial"
    ):
        return ("ად",)
    if inflection_class in {
        "vowel_o_stable",
        "vowel_u_stable",
        "vowel_a_stable_singular",
        "vowel_e_stable",
        "vowel_i_truncating_plural",
    }:
        if case == "genitive":
            return ("ს",)
        if case == "instrumental":
            return (
                ("თ",)
                if inflection_class in {"vowel_e_stable", "vowel_i_truncating_plural"}
                else ("თი",)
            )
        if case == "vocative" and inflection_class == "vowel_i_truncating_plural":
            return ("",)
    elif case == "vocative" and inflection_class != "vowel_o_truncating":
        return ("ვ", "ო")
    return (_VOWEL_ENDINGS[case],)


def _rule_paths(
    kind: str, case: str, number: str, extended: bool = False
) -> set[tuple[str, str]]:
    if kind == "plural_only" and number == "singular":
        return set()
    stem = _stem_variant(kind, number, case)
    endings = _endings(kind, number, case)
    if not extended:
        return {(stem, ending) for ending in endings}
    paths = set()
    stable_vowel = kind in {
        "vowel_o_stable",
        "vowel_u_stable",
        "vowel_a_stable_singular",
    }
    if case in {"dative", "genitive", "instrumental", "adverbial"}:
        if number == "singular" and stable_vowel and case == "genitive":
            paths.update((stem, ending + "ი") for ending in endings)
        elif number == "singular" and stable_vowel and case == "instrumental":
            paths.update(
                (stem, ending[:-1]) for ending in endings if ending.endswith("ი")
            )
        else:
            paths.update((stem, ending + "ა") for ending in endings)
        if number == "singular" and kind == "vowel_e_stable" and case == "instrumental":
            paths.add((stem, "თი"))
    # Genitive-based temporal nominals: მიწოდებისას, გადახდისას. The outer
    # dative follows the project's annotation convention; semantics is separate.
    if (
        number == "singular"
        and case == "dative"
        and kind in {"vowel_a_truncating", "vowel_a_syncopating_truncating"}
    ):
        genitive_stem = _stem_variant(kind, number, "genitive")
        paths.add((genitive_stem, "ისას"))
    # Contemporary literary plural: retain the full stem; -თა is genitive here,
    # not an assertion that its historical case syncretism is productive today.
    if number == "plural" and kind not in {"plural_only", "foreign_abbreviation"}:
        ending = {"nominative": "ნი", "genitive": "თა", "vocative": "ნო"}.get(case)
        if ending:
            paths.add(("stem", ending))
    return paths


def _clitic_suffix(form_or_ending: str) -> str:
    return "ც" if not form_or_ending or form_or_ending[-1] in "აეიოუ" else "აც"


def _suffix_morphemes(kind, case, number, ending):
    """Explain a compiler path; never discover an analysis by suffix guessing."""
    parts = []
    if ending.startswith("-"):
        parts.append(Morpheme("-", "linker", "orthographic_linker"))
        ending = ending[1:]
    if number == "plural":
        if ending in {"ნი", "ნო", "თა"}:
            return tuple(parts) + (Morpheme(ending, "suffix", "plural_and_case"),)
        if ending.startswith("ებ"):
            parts.append(Morpheme("ებ", "suffix", "plural"))
            ending = ending[2:]
    if not ending:
        return tuple(parts)
    if ending == "ისას":
        return tuple(parts) + (Morpheme(ending, "suffix", "temporal_nominal_ending"),)
    basic = [
        e.removeprefix("-").removeprefix("ებ")
        if number == "plural"
        else e.removeprefix("-")
        for e in _endings(kind, number, case)
    ]
    for suffix in basic:
        if suffix and ending.startswith(suffix):
            parts.append(Morpheme(suffix, "suffix", case))
            if ending != suffix:
                parts.append(
                    Morpheme(ending[len(suffix) :], "suffix", "extended_ending")
                )
            return tuple(parts)
    underlying = basic[0] if basic and basic[0] != ending else None
    return tuple(parts) + (Morpheme(ending, "suffix", case, underlying),)


def realizations(
    entry: NounEntry, *, case: str, number: str, include_extensions: bool = False
) -> tuple[str, ...]:
    """Expand one compiler rule for offline lexical checks, without building an FST.

    The expansion pipeline compares these spellings to external evidence.
    Runtime generation and analysis still use the compiled NounFST.
    """
    _validate_features(case, number)
    paths = _rule_paths(entry.inflection_class, case, number)
    if include_extensions:
        paths |= _rule_paths(entry.inflection_class, case, number, extended=True)
    forms = {getattr(entry, stem) + ending for stem, ending in paths}
    forms.update(
        variant.form
        for variant in entry.variants
        if (variant.case, variant.number) == (case, number)
    )
    if include_extensions and entry.inflection_class != "foreign_abbreviation":
        forms |= {form + _clitic_suffix(form) for form in forms}
    return tuple(sorted(forms))


def _literal(value: str) -> str:
    """Escape lexical characters so PyFoma cannot interpret them as RLG syntax."""
    return "".join("\\" + char for char in value)


def _compile(entries: tuple[NounEntry, ...]) -> FST:
    grammar = defaultdict(list)
    for inflection_class in sorted({entry.inflection_class for entry in entries}):
        for number in NUMBERS:
            for case in CASES:
                for extended in (False, True):
                    for variant, ending in _rule_paths(
                        inflection_class, case, number, extended
                    ):
                        state = f"{inflection_class}:{variant}"
                        suffix = "+extended" if extended else ""
                        grammar[state].append(
                            ((f"+noun+{number}+{case}{suffix}", _literal(ending)), "#")
                        )
                        if inflection_class != "foreign_abbreviation":
                            grammar[state].append(
                                (
                                    (
                                        f"+noun+{number}+{case}{suffix}+clitic",
                                        _literal(ending + _clitic_suffix(ending)),
                                    ),
                                    "#",
                                )
                            )
    for entry in entries:
        for variant in ("stem", "alternate_stem"):
            state = f"{entry.inflection_class}:{variant}"
            if state in grammar:
                grammar["Start"].append(
                    ((_literal(entry.lemma), _literal(getattr(entry, variant))), state)
                )
        for variant in entry.variants:
            grammar["Start"].append(
                (
                    (
                        _literal(entry.lemma)
                        + f"+noun+{variant.number}+{variant.case}",
                        _literal(variant.form),
                    ),
                    "#",
                )
            )
            if entry.inflection_class != "foreign_abbreviation":
                grammar["Start"].append(
                    (
                        (
                            _literal(entry.lemma)
                            + f"+noun+{variant.number}+{variant.case}+clitic",
                            _literal(variant.form + _clitic_suffix(variant.form)),
                        ),
                        "#",
                    )
                )
    tags = [f"+{tag}" for tag in ("noun", *NUMBERS, *CASES, "extended", "clitic")]
    return (
        FST.rlg(dict(grammar), "Start", multichar_symbols=tags)
        .epsilon_remove()
        .determinize()
        .minimize()
    )


class NounFST:
    """Compile once and reuse for analysis and generation; no network or corpus I/O."""

    def __init__(self, entries: Iterable[NounEntry]) -> None:
        self.entries = tuple(entries)
        if not self.entries:
            raise ValueError("The noun lexicon must not be empty")
        if any(not isinstance(entry, NounEntry) for entry in self.entries):
            raise TypeError("All entries must be NounEntry values")
        if len(set(self.entries)) != len(self.entries):
            raise ValueError("Duplicate lexical entries")
        # Different classes/stems for an identical lemma remain valid alternatives.
        self._fst = _compile(self.entries)
        self._by_lemma = defaultdict(list)
        for entry in self.entries:
            self._by_lemma[entry.lemma].append(entry)

    @classmethod
    def from_csv(cls, path: str | Path) -> "NounFST":
        """Read lexical fields/optional variants; corpus-reference columns are ignored."""
        fields = ("lemma", "stem", "alternate_stem", "inflection_class")
        entries = []
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not set(fields).issubset(reader.fieldnames or ()):
                raise ValueError(f"Noun CSV requires these columns: {fields}")
            for row in reader:
                try:
                    entries.append(NounEntry.from_row(row))
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid noun CSV row ending at line {reader.line_num}: {error}"
                    ) from error
        return cls(entries)

    def generate(
        self,
        lemma: str,
        *,
        case: str,
        number: str = "singular",
        include_extensions: bool = False,
    ) -> tuple[str, ...]:
        """Return supported spellings, or () for a lemma outside the lexicon."""
        lemma = _normalize(lemma)
        _validate_features(case, number)
        lexical = f"{lemma}+noun+{number}+{case}"
        forms = set(self._fst.generate(lexical))
        if include_extensions:
            forms.update(self._fst.generate(lexical + "+extended"))
            forms.update(self._fst.generate(lexical + "+clitic"))
            forms.update(self._fst.generate(lexical + "+extended+clitic"))
        return tuple(sorted(forms))

    def analyze(self, form: str) -> tuple[NounAnalysis, ...]:
        """Return all readings of one exact form, or () if unsupported."""
        form = _normalize(form)
        readings = set()
        for analysis in self._fst.analyze(form):
            lemma, _, number, case, *_style = analysis.split("+")
            origins = [
                entry.evidence
                for entry in self._by_lemma[lemma]
                if form
                in realizations(
                    entry, case=case, number=number, include_extensions=True
                )
            ]
            rank = {
                "reviewed": 4,
                "manual_review": 4,
                "seed_review": 4,
                "source_supported": 3,
                "rule_inferred": 2,
                "source_spelling_variant": 1,
            }
            origin = (
                max(origins, key=lambda value: rank.get(value, 0))
                if origins
                else "unknown"
            )
            readings.add(
                NounAnalysis(lemma=lemma, case=case, number=number, evidence=origin)
            )
        return tuple(sorted(readings))

    def decompose(self, form: str, reading: NounAnalysis) -> tuple[Decomposition, ...]:
        """Expose matching lexical stem/allomorph and the actual compiler endings.

        Unsupported lexical variants stay opaque. Different licensed stem
        analyses remain alternatives rather than being resolved by spelling.
        """
        form = _normalize(form)
        results = set()
        for entry in self._by_lemma.get(reading.lemma, ()):
            paths = _rule_paths(entry.inflection_class, reading.case, reading.number)
            paths |= _rule_paths(
                entry.inflection_class, reading.case, reading.number, extended=True
            )
            for variant, ending in paths:
                stem = getattr(entry, variant)
                base = stem + ending
                clitic = _clitic_suffix(base)
                if form != base and (
                    entry.inflection_class == "foreign_abbreviation"
                    or form != base + clitic
                ):
                    continue
                parts = (
                    Morpheme(
                        stem,
                        "stem",
                        "nominal_stem",
                        entry.stem if stem != entry.stem else None,
                    ),
                )
                parts += _suffix_morphemes(
                    entry.inflection_class, reading.case, reading.number, ending
                )
                if form != base:
                    parts += (Morpheme(clitic, "clitic", "additive"),)
                results.add(
                    Decomposition(parts, entry.inflection_class, entry.evidence)
                )
        return tuple(sorted(results, key=repr))
