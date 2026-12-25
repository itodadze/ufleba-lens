"""Local negation/modality cues for one explicitly supplied predicate scope.

Callers supply tokenized, unquoted, single-predicate clause scope and its predicate
index. This module does not split clauses or attach markers across predicates.
Only preverbal არ/ვერ/ნუ/უნდა are supported; unmarked means no supported cue was
found, not proof of positive polarity, factuality, or a completed action. Negative
pronouns, negative concord, lexical negation, and embedded scope need later work.

უნდა is labelled necessity, not automatically a legal obligation: deontic and
epistemic readings need context. Multiple cues (e.g. არ უნდა) preserve scope
uncertainty instead of choosing negated obligation versus prohibition/expectation.
Modal constructions are supplied by the caller; lexical უნდა ('wants') is not
analysed as a modal when it is itself the predicate.

Reference: https://nomadit.co.uk/conference/cess2019/paper/50426
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class StatementAnalysis:
    predicate: str
    status: Literal["resolved", "ambiguous"]
    polarity: Literal["unmarked", "negative", "undetermined"]
    modality: Literal[
        "unmarked", "necessity", "inability", "prohibition", "undetermined"
    ]
    cues: tuple[str, ...]
    explanations: tuple[str, ...]


_CUES = {
    "არ": ("negative", "unmarked"),
    "ვერ": ("negative", "inability"),
    "ნუ": ("negative", "prohibition"),
    "უნდა": ("unmarked", "necessity"),
}


def analyze_statement(
    tokens: Sequence[str], *, predicate_index: int
) -> StatementAnalysis:
    """Report local cues, conditional on a supplied single-predicate scope."""
    if isinstance(tokens, str) or any(
        not isinstance(token, str) or not token or any(c.isspace() for c in token)
        for token in tokens
    ):
        raise TypeError(
            "tokens must be a sequence of nonempty word/punctuation strings"
        )
    if type(predicate_index) is not int or not 0 <= predicate_index < len(tokens):
        raise ValueError("predicate_index must identify a token in this scope")
    cues = tuple(token for token in tokens[:predicate_index] if token in _CUES)
    predicate = tokens[predicate_index]
    if len(cues) > 1:
        return StatementAnalysis(
            predicate,
            "ambiguous",
            "undetermined",
            "undetermined",
            cues,
            (
                "multiple_cues: scope/negative concord must be resolved before interpreting the event.",
            ),
        )
    if not cues:
        return StatementAnalysis(
            predicate,
            "resolved",
            "unmarked",
            "unmarked",
            (),
            (
                "no_supported_cue: polarity and event factuality are not established by absence of a cue.",
            ),
        )
    polarity, modality = _CUES[cues[0]]
    return StatementAnalysis(
        predicate,
        "resolved",
        polarity,
        modality,
        cues,
        (
            f"preverbal_{cues[0]}: local {polarity} polarity / {modality} modality; event occurrence is not inferred.",
        ),
    )
