"""Construction-based analysis; no sentence IDs, answer files or LLM calls.

These rules are a development baseline, not a general legal reasoning engine.
Unsupported/ambiguous inputs return no guessed semantic graph.
"""

from ufleba_lens.semantics.builder import Ambiguous, RuleMismatch
from ufleba_lens.semantics.conditional import (
    conditional_confirmation,
    delivery_deadline,
)
from ufleba_lens.semantics.input import annotated_words
from ufleba_lens.semantics.modal import simple_obligation, simple_permission
from ufleba_lens.semantics.models import Analysis
from ufleba_lens.semantics.permission import consent_withdrawal, undersupply_refusal
from ufleba_lens.semantics.relative import relative_judgment

_RULES = (
    relative_judgment,
    conditional_confirmation,
    consent_withdrawal,
    delivery_deadline,
    undersupply_refusal,
    simple_permission,
    simple_obligation,
)


def analyze(sentence):
    """Infer structure from annotated words; keep unsupported cases explicit."""
    words = annotated_words(sentence)
    return analyze_words(sentence["text"], words)


def analyze_words(text, words):
    """Shared construction rules for reviewed and automatically selected words."""
    candidates, failures, ambiguous = [], [], False
    for rule in _RULES:
        try:
            candidates.append(rule(text, words))
        except RuleMismatch as error:
            ambiguous |= isinstance(error, Ambiguous)
            failures.append(f"{rule.__name__}: {error}")
    if len(candidates) == 1:
        return candidates[0]
    return Analysis(
        text,
        tuple(w.form for w in words),
        "ambiguous" if len(candidates) > 1 or ambiguous else "unsupported",
        notes=(
            "No unique supported construction found for the supplied readings.",
            *failures,
        ),
    ).validate()
