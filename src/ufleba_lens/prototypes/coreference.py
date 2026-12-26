"""Agreement filtering for selected third-person Georgian pronoun references.

The caller supplies eligible preceding discourse mentions. Mention detection,
discourse scope, binding constraints, semantic compatibility, and reflexives are
not inferred. In particular, a unique grammatical match is conditional on this
supplied pool, not proof of identity. Do not choose the nearest mention or infer
gender. Unknown mention agreement stays eligible instead of being discarded.

მისთვის (L19) and მის (L20) illustrate references to earlier participants whose
case need not match the pronoun's. Only the listed personal/possessive forms are
supported; ambiguous demonstrative readings of ის and reflexives are excluded.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from ufleba_lens.prototypes.morphology import Agreement


@dataclass(frozen=True)
class Mention:
    id: int
    text: str
    agreement: Agreement | None

    def __post_init__(self) -> None:
        if type(self.id) is not int or self.id < 1:
            raise ValueError("mention id must be a positive integer")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("mention text must be a nonblank string")
        if self.agreement is not None and not isinstance(self.agreement, Agreement):
            raise TypeError("mention agreement must be Agreement or None")


@dataclass(frozen=True)
class ReferenceResult:
    status: Literal["resolved", "ambiguous", "incomplete", "unresolved", "unknown"]
    candidates: tuple[Mention, ...]
    explanations: tuple[str, ...]


_PRONOUNS = {
    form: Agreement(3, number)
    for number, forms in (
        ("singular", ("მის", "მისი", "მისთვის", "მას")),
        ("plural", ("მათი", "მათთვის", "მათ", "ისინი")),
    )
    for form in forms
}


def resolve_reference(form: str, antecedents: Iterable[Mention]) -> ReferenceResult:
    """Keep grammatically compatible eligible mentions, without identity guesses."""
    if not isinstance(form, str):
        raise TypeError("form must be a string")
    mentions = tuple(antecedents)
    if any(not isinstance(mention, Mention) for mention in mentions):
        raise TypeError("antecedents must contain Mention values")
    if len({mention.id for mention in mentions}) != len(mentions):
        raise ValueError("mention IDs must be unique")
    agreement = _PRONOUNS.get(form)
    if agreement is None:
        return ReferenceResult("unknown", (), ("unsupported_pronoun",))
    matches = tuple(
        mention
        for mention in mentions
        if mention.agreement is None or mention.agreement == agreement
    )
    if not matches:
        status = "unresolved"
    elif len(matches) > 1:
        status = "ambiguous"
    elif matches[0].agreement is None:
        status = "incomplete"
    else:
        status = "resolved"
    return ReferenceResult(
        status,
        matches,
        (
            f"third_person_{agreement.number}: filter only by known agreement; case, gender, and proximity do not select an antecedent.",
        ),
    )
