"""Validated grammatical lexical properties, separate from algorithms/examples."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from ufleba_lens.morphology.nouns.fst import CASES
from ufleba_lens.paths import PROJECT_ROOT
from ufleba_lens.text import normalize

LEXICON_PATH = Path("data/lexicon/grammar.json")


@dataclass(frozen=True)
class PersonalPronoun:
    form: str
    person: int
    number: str
    identifier: str
    adposition_host: str
    nonstandard_host: str


@dataclass(frozen=True)
class Adposition:
    form: str
    case: str
    positions: tuple[str, ...]


@dataclass(frozen=True)
class FrameEvidence:
    supports: str
    source: str
    location: str
    method: str
    note: str


@dataclass(frozen=True)
class VerbFrame:
    lemma: str
    source_citation: str
    verb_class: str
    indirect_object: bool | None
    evidence: tuple[FrameEvidence, ...] = ()


@dataclass(frozen=True)
class GrammarLexicon:
    personal_pronouns: tuple[PersonalPronoun, ...]
    adpositions: tuple[Adposition, ...]
    verb_frames: tuple[VerbFrame, ...]
    possessives: frozenset[str]
    coordinators: frozenset[str]
    clause_boundaries: frozenset[str]

    def pronoun(self, form):
        return next(
            (
                p
                for p in self.personal_pronouns
                if form in {p.form, p.adposition_host, p.nonstandard_host}
            ),
            None,
        )

    def adposition(self, form):
        return next((p for p in self.adpositions if p.form == form), None)

    def verb_frame(self, reading):
        return next(
            (
                f
                for f in self.verb_frames
                if (f.lemma, f.source_citation)
                == (reading.lemma, reading.source_citation)
            ),
            None,
        )


def _unique(rows, key, label):
    values = [key(row) for row in rows]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {label} in grammar lexicon")


def load_lexicon(path):
    """Reject malformed properties; missing verb entries never imply a class."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != "1.1":
        raise ValueError("Expected grammar lexicon version 1.1")
    try:
        pronouns = tuple(PersonalPronoun(**r) for r in data["personal_pronouns"])
        adpositions = tuple(
            Adposition(r["form"], r["case"], tuple(r["positions"]))
            for r in data["adpositions"]
        )
        frames = tuple(
            VerbFrame(
                **{k: v for k, v in r.items() if k != "evidence"},
                evidence=tuple(FrameEvidence(**e) for e in r["evidence"]),
            )
            for r in data["verb_frames"]
        )
        lexicon = GrammarLexicon(
            pronouns,
            adpositions,
            frames,
            *(
                frozenset(data[k])
                for k in ("possessives", "coordinators", "clause_boundaries")
            ),
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Incomplete grammar lexicon") from error
    if (
        any(
            not isinstance(value, str)
            for p in pronouns
            for value in (p.form, p.identifier, p.adposition_host, p.nonstandard_host)
        )
        or any(not isinstance(p.form, str) for p in adpositions)
        or any(
            not isinstance(f.lemma, str) or not isinstance(f.source_citation, str)
            for f in frames
        )
    ):
        raise ValueError("Grammar lexical names must be strings")
    _unique(pronouns, lambda p: p.form, "personal pronoun")
    _unique(pronouns, lambda p: p.identifier, "pronoun identifier")
    _unique(adpositions, lambda p: p.form, "adposition")
    _unique(frames, lambda f: (f.lemma, f.source_citation), "verb frame")
    if any(
        type(p.person) is not int
        or p.person not in {1, 2}
        or p.number not in {"singular", "plural"}
        for p in pronouns
    ):
        raise ValueError("Invalid personal-pronoun agreement")
    if any(
        p.case not in CASES
        or not p.positions
        or not set(p.positions) <= {"before", "after"}
        for p in adpositions
    ):
        raise ValueError("Invalid adposition case/position")
    if any(
        f.verb_class != "class_1_transitive"
        or (f.indirect_object is not None and type(f.indirect_object) is not bool)
        for f in frames
    ):
        raise ValueError("Unsupported verb class or valency")
    for frame in frames:
        if not any(e.supports == "verb_class" for e in frame.evidence) or (
            frame.indirect_object is not None
            and not any(e.supports == "indirect_object" for e in frame.evidence)
        ):
            raise ValueError(f"Missing property evidence for {frame.source_citation}")
        for evidence in frame.evidence:
            if (
                evidence.supports not in {"verb_class", "indirect_object"}
                or evidence.method
                not in {"project_review", "source_verified", "morphology_attestation"}
                or any(
                    not isinstance(v, str) or not v.strip()
                    for v in (evidence.source, evidence.location, evidence.note)
                )
            ):
                raise ValueError("Invalid verb-frame evidence")
            address = urlsplit(evidence.source)
            if (
                address.scheme and (address.scheme != "https" or not address.netloc)
            ) or (
                not address.scheme
                and (
                    address.netloc
                    or Path(evidence.source).is_absolute()
                    or ".." in Path(evidence.source).parts
                )
            ):
                raise ValueError(
                    "Evidence sources must be HTTPS links or project-relative paths"
                )
    words = [
        *(p.form for p in pronouns),
        *(p.adposition_host for p in pronouns),
        *(p.nonstandard_host for p in pronouns),
        *(p.form for p in adpositions),
        *(f.lemma for f in frames),
        *(f.source_citation for f in frames),
        *lexicon.possessives,
    ]
    if any(
        not isinstance(w, str)
        or not w
        or normalize(w) != w
        or any(c.isspace() for c in w)
        for w in words
    ):
        raise ValueError("Grammar lexical forms must be normalized single words")
    return lexicon


def validate_inventory(lexicon, verbs):
    """Check lexical identity against real morphology, not the asserted valency.

    Attestation establishes that the lexeme exists in our engine. It does not
    independently validate a reviewer-assigned class or argument structure.
    """
    pairs = {
        (item.analysis.lemma, item.analysis.source_citation) for item in verbs.forms
    }
    pairs.update((rule.lemma, rule.source_citation) for rule in verbs.rules)
    missing = [
        (f.lemma, f.source_citation)
        for f in lexicon.verb_frames
        if (f.lemma, f.source_citation) not in pairs
    ]
    if missing:
        raise ValueError(
            "Grammar frames have no matching morphology lexeme: "
            + ", ".join(f"{lemma}/{citation}" for lemma, citation in missing)
        )
    return {
        "frames": len(lexicon.verb_frames),
        "attested_lexemes": len(lexicon.verb_frames),
        "unknown_valency": sum(f.indirect_object is None for f in lexicon.verb_frames),
        "note": "Lexeme attestation is distinct from independent validation of lexical properties.",
    }


@lru_cache(maxsize=4)
def _cached_lexicon(path, modified, size):
    return load_lexicon(path)


def default_lexicon():
    path = PROJECT_ROOT / LEXICON_PATH
    stat = path.stat()
    return _cached_lexicon(path, stat.st_mtime_ns, stat.st_size)
