"""Phase 1 prototype for selected Georgian verb agreement and screeve patterns.

C03 and C12 share გამოგიგზავნით but differ in subject number. Final -თ
can mark subject plural, recipient plural, or both; polite address is grammatical
plural without asserting the recipient's real-world headcount. The sending rule
recognizes გამო- + გი- + გზავნ- + ი/ე + optional თ (future/aorist).

Two lexical entries illustrate why person markers need a verb-specific analysis:
მიმიღია has a first-person inverted subject (C16), whereas ჩამომეჭრა has a
third-person subject and a first-person affected indirect object (C31). Roles
follow the corpus convention; direct-object agreement is outside this prototype.

Coverage is only these sending forms and the two lexical entries, not complete
Georgian morphology or an FST. Hints must be explicitly supplied agreement facts;
this module does not parse sentences, infer speaker roles, or read annotations.
Alternatives are preserved when hints cannot resolve them. Unknown forms and
known forms that conflict with hints have distinct result statuses.

Rule references:
https://www.mdpi.com/2226-471X/7/4/314 (agreement and inversion)
https://lingua.ge/verbs/გაგზავნა/ (sending stems and screeve endings)
https://lingua.ge/verbs/მიღება/ (first-perfect paradigm)
https://www.smg.surrey.ac.uk/features/morphosemantic/screeve/ (screeves)
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from ufleba_lens.prototypes.disambiguation import WordAnalysis


@dataclass(frozen=True)
class Agreement:
    """Grammatical person and number for one participant."""

    person: int
    number: Literal["singular", "plural"]

    def __post_init__(self) -> None:
        if type(self.person) is not int or self.person not in (1, 2, 3):
            raise ValueError("person must be an integer: 1, 2, or 3")
        if self.number not in ("singular", "plural"):
            raise ValueError("number must be singular or plural")


@dataclass(frozen=True)
class VerbAnalysis:
    """One supported reading; rule names identify the explanation below."""

    lemma: str
    screeve: str
    subject: Agreement
    indirect_object: Agreement | None
    rule: str


@dataclass(frozen=True)
class AnalysisResult:
    """A resolved reading, alternatives, an unsupported form, or conflicting hints."""

    status: Literal["resolved", "ambiguous", "unknown", "conflict"]
    candidates: tuple[VerbAnalysis, ...]


_SEND = re.compile(r"გამოგიგზავნ(?P<screeve_marker>[იე])(?P<plural_marker>თ?)")
_SEND_SCREEVES = {"ი": "future", "ე": "aorist"}

# Lexical exceptions are intentionally restricted to the corpus examples.
# In receive_first_perfect_inversion, მ- marks the inverted subject.
# In charge_aorist_affected_object, მ- marks a distinct affected indirect object.
_LEXICAL_ENTRIES = {
    "მიმიღია": VerbAnalysis(
        lemma="მიღება",
        screeve="first_perfect",
        subject=Agreement(1, "singular"),
        indirect_object=None,
        rule="receive_first_perfect_inversion",
    ),
    "ჩამომეჭრა": VerbAnalysis(
        lemma="ჩამოჭრა",
        screeve="aorist",
        subject=Agreement(3, "singular"),
        indirect_object=Agreement(1, "singular"),
        rule="charge_aorist_affected_object",
    ),
}


def analyze_verb(
    form: str,
    *,
    subject: Agreement | None = None,
    indirect_object: Agreement | None = None,
) -> AnalysisResult:
    """Analyze one exact token, optionally filtering by known agreement facts.

    For example, subject=Agreement(1, "plural") represents explicit ჩვენ.
    With გამოგიგზავნით this still leaves two recipient-number alternatives;
    indirect_object=Agreement(2, "plural") supplies an additional constraint.
    Neither hint is discovered automatically or copied from a corpus record.
    """
    if not isinstance(form, str):
        raise TypeError("form must be a string")
    for name, hint in (("subject", subject), ("indirect_object", indirect_object)):
        if hint is not None and not isinstance(hint, Agreement):
            raise TypeError(f"{name} must be Agreement or None")

    candidates = _candidates(form)
    if not candidates:
        return AnalysisResult("unknown", ())
    filtered = tuple(
        candidate
        for candidate in candidates
        if (subject is None or candidate.subject == subject)
        and (indirect_object is None or candidate.indirect_object == indirect_object)
    )
    if not filtered:
        return AnalysisResult("conflict", ())
    status = "resolved" if len(filtered) == 1 else "ambiguous"
    return AnalysisResult(status, filtered)


def _candidates(form: str) -> tuple[VerbAnalysis, ...]:
    match = _SEND.fullmatch(form)
    if match:
        screeve = _SEND_SCREEVES[match["screeve_marker"]]
        # With -თ at least one participant is plural; without it both are singular.
        numbers = (
            (("singular", "plural"), ("plural", "singular"), ("plural", "plural"))
            if match["plural_marker"]
            else (("singular", "singular"),)
        )
        return tuple(
            VerbAnalysis(
                lemma="გამოგზავნა",
                screeve=screeve,
                subject=Agreement(1, subject_number),
                indirect_object=Agreement(2, recipient_number),
                rule=f"send_{screeve}",
            )
            for subject_number, recipient_number in numbers
        )
    entry = _LEXICAL_ENTRIES.get(form)
    return (entry,) if entry else ()


@dataclass(frozen=True)
class Segment:
    """An exact surface component with a lexical analysis."""

    form: str
    analysis: WordAnalysis


@dataclass(frozen=True)
class Segmentation:
    """One reconstruction of a written token; components concatenate exactly."""

    components: tuple[Segment, ...]
    rule: str


@dataclass(frozen=True)
class SegmentationResult:
    """Supported segmentations; unknown words are never split by suffix alone."""

    status: Literal["resolved", "ambiguous", "unknown"]
    candidates: tuple[Segmentation, ...]


# Attested nominal bases, not a dictionary of complete segmentation answers.
# Inflected bases are explicit; deriving their noun declensions belongs to FST.
_NOMINAL_BASES = {
    "ბათილი": WordAnalysis("ბათილი", "adjective", "nominative"),
    "ვალდებული": WordAnalysis("ვალდებული", "adjective", "nominative"),
    "კავშირ": WordAnalysis("კავშირი", "noun"),
    "მომხმარებლების": WordAnalysis("მომხმარებელი", "noun", "genitive"),
    "რეკლამა": WordAnalysis("რეკლამა", "noun", "nominative"),
}
_BOUND_ENDINGS = {
    "ა": (Segment("ა", WordAnalysis("ყოფნა", "auxiliary_verb", verb_form="finite")),),
    "ში": (Segment("ში", WordAnalysis("ში", "adposition")),),
    "ზე": (Segment("ზე", WordAnalysis("ზე", "adposition")),),
    "თვის": (Segment("თვის", WordAnalysis("თვის", "adposition")),),
}
_POSTPOSITION_CASES = {"ში": "dative", "ზე": "dative", "თვის": "genitive"}
# Only these two transparent postposition/copula combinations are supported.
for _postposition in ("ში", "ზე"):
    _BOUND_ENDINGS[_postposition + "ა"] = (
        _BOUND_ENDINGS[_postposition] + _BOUND_ENDINGS["ა"]
    )


def segment_word(
    form: str, *, nominal_bases: Mapping[str, WordAnalysis] | None = None
) -> SegmentationResult:
    """Recognize selected bound postpositions/copulas using licensed bases.

    Covers ბათილია, ვალდებულია, კავშირშია, მომხმარებლებისთვის, and
    რეკლამაში, plus combinations licensed by an explicitly supplied base lexicon.
    This is segmentation, not stem discovery or a complete morphological parse.
    The default lexicon has only five bases; unmatched forms return unknown.
    Known finite verbs (including მიმიღია) stay whole. Among nominal readings,
    all supported segmentations survive rather than preferring the longest base.
    Bare nominal bases are not analysed here. A direct copula requires a licensed
    nominative base, preventing genitive emphatic -ა from being split as 'is'.
    """
    if not isinstance(form, str):
        raise TypeError("form must be a string")
    bases = _NOMINAL_BASES if nominal_bases is None else nominal_bases
    if not isinstance(bases, Mapping):
        raise TypeError("nominal_bases must be a mapping")
    for base, analysis in bases.items():
        if not isinstance(base, str) or not base or any(c.isspace() for c in base):
            raise ValueError("nominal bases must be nonempty single-word strings")
        if not isinstance(analysis, WordAnalysis) or analysis.part_of_speech not in {
            "noun",
            "proper_noun",
            "adjective",
        }:
            raise ValueError(
                "nominal bases require noun/proper-noun/adjective analyses"
            )

    verb = analyze_verb(form)
    if verb.candidates:
        readings = tuple(
            dict.fromkeys(
                Segmentation(
                    (
                        Segment(
                            form,
                            WordAnalysis(candidate.lemma, "verb", verb_form="finite"),
                        ),
                    ),
                    "finite_verb_intact",
                )
                for candidate in verb.candidates
            )
        )
    else:
        readings = []
        for base, analysis in bases.items():
            if not form.startswith(base):
                continue
            suffix = form[len(base) :]
            if suffix not in _BOUND_ENDINGS:
                continue
            ending = _BOUND_ENDINGS[suffix]
            postposition = ending[0].analysis.part_of_speech == "adposition"
            if postposition:
                if analysis.part_of_speech == "adjective":
                    continue
                analysis = replace(analysis, case=_POSTPOSITION_CASES[ending[0].form])
            elif analysis.case != "nominative":
                continue
            readings.append(
                Segmentation(
                    (Segment(base, analysis), *ending),
                    "licensed_nominal_base_and_bound_endings",
                )
            )
        readings = tuple(readings)
    status = (
        "unknown" if not readings else "resolved" if len(readings) == 1 else "ambiguous"
    )
    return SegmentationResult(status, readings)
