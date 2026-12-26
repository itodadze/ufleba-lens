"""Explainable findings with original-text offsets; applying edits is explicit."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Suggestion:
    replacement: str
    score: float
    distance: int
    context_gain: float


@dataclass(frozen=True)
class Issue:
    rule_id: str
    kind: str
    start: int
    end: int
    original: str
    message: str
    suggestions: tuple[Suggestion, ...] = ()
    related_rules: tuple[str, ...] = ()

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class ClauseLink:
    """Zero-based token indices; supplied syntax, never inferred from word order."""

    predicate: int
    subject: int | None = None
    direct_object: int | None = None
    verb_class: str = "class_1_transitive"


@dataclass(frozen=True)
class ModifierLink:
    modifier: int
    head: int


@dataclass(frozen=True)
class CheckResult:
    text: str
    issues: tuple[Issue, ...]

    def to_dict(self):
        return {"text": self.text, "issues": [issue.to_dict() for issue in self.issues]}


def apply_edits(text, edits):
    """Apply selected (start, end, original, replacement) edits without re-spacing."""
    edits = sorted(edits)
    previous = 0
    pieces = []
    for start, end, original, replacement in edits:
        if (
            not 0 <= start < end <= len(text)
            or start < previous
            or text[start:end] != original
        ):
            raise ValueError("Edits overlap, are out of bounds, or refer to stale text")
        pieces.extend((text[previous:start], replacement))
        previous = end
    return "".join((*pieces, text[previous:]))
