"""Shared immutable morphology results for lexical, noun and verb analyzers."""

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Morpheme:
    """An evidenced surface piece; underlying records an elided/allomorphic form."""

    form: str
    kind: str
    function: str
    underlying: str | None = None

    def __post_init__(self):
        if self.kind not in {
            "stem",
            "prefix",
            "suffix",
            "clitic",
            "postposition",
            "copula",
            "linker",
            "lexical_form",
        }:
            raise ValueError("Unsupported morpheme kind")
        if not isinstance(self.form, str) or any(c.isspace() for c in self.form):
            raise ValueError("Morphemes must be strings without whitespace")
        if self.underlying is not None and (
            not isinstance(self.underlying, str)
            or not self.underlying
            or any(c.isspace() for c in self.underlying)
        ):
            raise ValueError("An underlying form must be a nonempty word")
        if not self.form and not self.underlying:
            raise ValueError("An empty surface needs a known underlying form")
        if self.kind in {"stem", "lexical_form"} and not self.form:
            raise ValueError("A lexical host must retain a nonempty surface")
        if not isinstance(self.function, str) or not self.function:
            raise ValueError("A morpheme needs a function")


@dataclass(frozen=True)
class Decomposition:
    """One supported decomposition, preserving alternatives and exact spelling.

    A lexical_form is deliberately opaque: only its attached endings are split.
    A verb stem is a screeve stem, not a claim to have isolated its bare root.
    """

    morphemes: tuple[Morpheme, ...]
    rule: str
    evidence: str = "rule_inferred"

    def __post_init__(self):
        object.__setattr__(self, "morphemes", tuple(self.morphemes))
        if not self.morphemes or any(
            not isinstance(m, Morpheme) for m in self.morphemes
        ):
            raise ValueError("A decomposition needs morphemes")
        if not self.surface or not isinstance(self.rule, str) or not self.rule:
            raise ValueError("A decomposition needs a surface and rule")

    @property
    def surface(self):
        return "".join(m.form for m in self.morphemes)

    @property
    def status(self):
        return (
            "partial"
            if any(m.kind == "lexical_form" for m in self.morphemes)
            else "complete"
        )

    def to_dict(self):
        return {
            "status": self.status,
            "rule": self.rule,
            "evidence": self.evidence,
            "morphemes": [asdict(m) for m in self.morphemes],
        }


@dataclass(frozen=True)
class SurfaceComponent:
    form: str
    lemma: str
    part_of_speech: str


@dataclass(frozen=True)
class MorphAnalysis:
    lemma: str
    part_of_speech: str
    features: tuple[tuple[str, str | int | bool], ...] = ()
    components: tuple[SurfaceComponent, ...] = ()
    evidence: str = field(default="source_supported", compare=False)
    source: str = field(default="lexical", compare=False)
    lemma_convention: str | None = field(default=None, compare=False)
    lemma_evidence: str | None = field(default=None, compare=False)
    decompositions: tuple[Decomposition, ...] = field(default=(), compare=False)

    @property
    def decomposition_status(self):
        if self.decompositions:
            return (
                "complete"
                if any(d.status == "complete" for d in self.decompositions)
                else "partial"
            )
        return (
            "not_applicable"
            if self.part_of_speech in {"punctuation", "symbol"}
            else "unavailable"
        )

    @classmethod
    def create(cls, lemma, part_of_speech, features=None, **metadata):
        return cls(
            lemma,
            part_of_speech,
            tuple(
                sorted(
                    (key, value)
                    for key, value in (features or {}).items()
                    if value is not None
                )
            ),
            **metadata,
        )

    def feature(self, name):
        return dict(self.features).get(name)

    def to_dict(self):
        return {
            "lemma": self.lemma,
            "part_of_speech": self.part_of_speech,
            "features": dict(self.features),
            "evidence": self.evidence,
            "source": self.source,
            "lemma_convention": self.lemma_convention,
            "lemma_evidence": self.lemma_evidence,
            "decomposition_status": self.decomposition_status,
            "decompositions": [d.to_dict() for d in self.decompositions],
            "components": [
                {
                    "form": item.form,
                    "lemma": item.lemma,
                    "part_of_speech": item.part_of_speech,
                }
                for item in self.components
            ],
        }
