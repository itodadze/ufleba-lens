"""Filter morphological alternatives in selected Georgian modifier constructions.

Phase 1 supports two cases of morphological ambiguity from the corpus:
* L01/L03: an attributive adjective has the nominative/genitive case of its
  explicitly identified nominal head, although its surface form is unchanged.
* C33/C35: among adjective/adverb alternatives, a directly modified nominal
  head selects the adjective; a non-nominal participial head selects the adverb.

These are bounded construction rules, not universal Georgian case agreement or
an assumption that adjacent words modify one another. In particular, copying a
noun's dative/instrumental case onto an adjective is outside this prototype.

Callers supply valid candidate analyses and, optionally, an established direct
modifier-to-head link with one known head analysis. This module neither generates
candidates from spelling nor discovers syntactic links. Production candidates
will come from morphology and links from syntax; corpus labels are test answers.
No words, sentence IDs, or corpus files are consulted by the filtering rules.

Unspecified candidate case remains possible. Unsupported head categories or
candidate inventories leave the alternatives unchanged. Explanations identify
each applied rule, including rules that expose conflicting evidence.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class WordAnalysis:
    """An upstream grammatical analysis; omitted features are unspecified."""

    lemma: str
    part_of_speech: str
    case: str | None = None
    verb_form: str | None = None


@dataclass(frozen=True)
class ModifierContext:
    """An explicitly established direct modifier link to a known head analysis.

    Mere word order is not sufficient evidence for constructing this context.
    """

    head: WordAnalysis

    def __post_init__(self) -> None:
        if not isinstance(self.head, WordAnalysis):
            raise TypeError("head must be WordAnalysis")


@dataclass(frozen=True)
class DisambiguationResult:
    """Status within the supplied candidate set, surviving readings, and reasons."""

    status: Literal["resolved", "ambiguous", "unknown", "conflict"]
    candidates: tuple[WordAnalysis, ...]
    explanations: tuple[str, ...]


def disambiguate(
    candidates: Iterable[WordAnalysis],
    *,
    context: ModifierContext | None = None,
) -> DisambiguationResult:
    """Filter supported alternatives using supplied context, without guessing.

    No candidates means unknown; removing every candidate means conflict. A
    single surviving reading is resolved only within the supplied inventory.
    Duplicate analyses are collapsed without changing the order of readings.
    """
    if context is not None and not isinstance(context, ModifierContext):
        raise TypeError("context must be ModifierContext or None")
    supplied = tuple(candidates)
    if any(not isinstance(candidate, WordAnalysis) for candidate in supplied):
        raise TypeError("candidates must contain WordAnalysis values")
    remaining = tuple(dict.fromkeys(supplied))
    if not remaining:
        return DisambiguationResult("unknown", (), ())

    explanations = []
    if context and all(
        candidate.part_of_speech in {"adjective", "adverb"} for candidate in remaining
    ):
        head = context.head
        if head.part_of_speech in {"noun", "proper_noun"}:
            remaining = tuple(
                candidate
                for candidate in remaining
                if candidate.part_of_speech == "adjective"
            )
            explanations.append(
                "nominal_modifier: the supplied nominal head selects adjective "
                "readings in this supported modifier construction."
            )
            if head.case in {"nominative", "genitive"}:
                remaining = tuple(
                    candidate
                    for candidate in remaining
                    if candidate.case is None or candidate.case == head.case
                )
                explanations.append(
                    "attributive_case_agreement: the supplied "
                    f"{head.case} head retains matching or unspecified adjective case."
                )
        elif (
            head.part_of_speech in {"adjective", "verb"}
            and head.verb_form == "participle"
        ):
            remaining = tuple(
                candidate
                for candidate in remaining
                if candidate.part_of_speech == "adverb"
            )
            explanations.append(
                "participle_modifier: the supplied non-nominal participial head "
                "selects adverb readings in this supported modifier construction."
            )

    if not remaining:
        status = "conflict"
    elif len(remaining) == 1:
        status = "resolved"
    else:
        status = "ambiguous"
    return DisambiguationResult(status, remaining, tuple(explanations))
