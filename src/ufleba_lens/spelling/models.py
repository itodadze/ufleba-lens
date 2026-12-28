"""Explainable findings with original-text offsets; applying edits is explicit."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Suggestion:
    replacement: str
    score: float
    distance: int
    context_gain: float


@dataclass(frozen=True)
class EditDependency:
    start: int
    end: int
    original: str
    replacements: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Diagnostic:
    code: str
    check: str
    message: str
    start: int
    end: int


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
    dependencies: tuple[EditDependency, ...] = ()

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
    diagnostics: tuple[Diagnostic, ...] = ()

    def to_dict(self):
        return {
            "text": self.text,
            "issues": [issue.to_dict() for issue in self.issues],
            "diagnostics": [asdict(d) for d in self.diagnostics],
            "coverage": "limited" if self.diagnostics else "supported_checks_only",
        }


class CorrectionDependencyError(ValueError):
    """A selected correction needs another compatible edit in the same preview."""


def preview_corrections(result, edits):
    """Validate proposed edits and their dependencies before returning a preview.

    Accept a CheckResult or its JSON representation. Never auto-select edits.
    Identical selections from overlapping explanations are applied only once.
    """
    data = result.to_dict() if isinstance(result, CheckResult) else result
    edits = tuple(dict.fromkeys(tuple(edit) for edit in edits))
    preview = apply_edits(data["text"], edits)
    selected = {(start, end): replacement for start, end, _, replacement in edits}
    for start, end, original, replacement in edits:
        issues = [
            i
            for i in data["issues"]
            if (i["start"], i["end"], i["original"]) == (start, end, original)
            and any(s["replacement"] == replacement for s in i["suggestions"])
        ]
        if not issues:
            raise ValueError("Select a correction proposed for this checked text")
        for issue in issues:
            for dependency in issue.get("dependencies", ()):
                if (
                    data["text"][dependency["start"] : dependency["end"]]
                    != dependency["original"]
                ):
                    raise ValueError("Correction dependency refers to stale text")
                if (
                    selected.get((dependency["start"], dependency["end"]))
                    not in dependency["replacements"]
                ):
                    options = ", ".join(dependency["replacements"])
                    raise CorrectionDependencyError(
                        f"Changing {original!r} also requires changing {dependency['original']!r} to: {options}. {dependency['reason']}"
                    )
    return preview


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
