"""Bounded interpretation of omitted participants and second-person address.

Omission is conditional on caller-supplied expressed roles and the existing verb
analyses. Recover only grammatical person/number for subject and indirect object;
do not invent an identity, a direct object, a name, or a synthetic noun phrase.
Keep correlated readings together rather than combining person features freely.

For address, explicit grammatical agreement is input, not a guessed -თ suffix.
Second-person plural can address one person politely or multiple people with
either register. Knowing politeness alone therefore cannot fix real headcount.
This covers ordinary familiar/polite address, not literary or exceptional usage.
Here polite means honorific address, not whether the wording is courteous.

Reference: https://en.wiktionary.org/wiki/თქვენ
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from ufleba_lens.prototypes.morphology import Agreement, AnalysisResult


@dataclass(frozen=True)
class OmittedParticipant:
    role: Literal["subject", "indirect_object"]
    agreement: Agreement


@dataclass(frozen=True)
class OmissionResult:
    status: Literal["resolved", "ambiguous", "unknown", "conflict"]
    candidates: tuple[tuple[OmittedParticipant, ...], ...]
    explanations: tuple[str, ...]


def infer_omitted_participants(
    analysis: AnalysisResult, *, expressed_roles: Iterable[str] = ()
) -> OmissionResult:
    """Recover unexpressed agreement roles, preserving alternatives and pairing."""
    if not isinstance(analysis, AnalysisResult):
        raise TypeError("analysis must be a verb AnalysisResult")
    expressed = set(expressed_roles)
    if expressed - {"subject", "indirect_object"}:
        raise ValueError("expressed_roles supports only subject and indirect_object")
    if not analysis.candidates:
        return OmissionResult(analysis.status, (), ("no_supported_verb_reading",))
    readings = tuple(
        dict.fromkeys(
            tuple(
                OmittedParticipant(role, agreement)
                for role, agreement in (
                    ("subject", candidate.subject),
                    ("indirect_object", candidate.indirect_object),
                )
                if agreement is not None and role not in expressed
            )
            for candidate in analysis.candidates
        )
    )
    return OmissionResult(
        "resolved" if len(readings) == 1 else "ambiguous",
        readings,
        (
            "agreement_only: supplied expressed roles are excluded; no discourse identity or real headcount is inferred.",
        ),
    )


@dataclass(frozen=True)
class AddressReading:
    addressees: Literal["one", "multiple"]
    polite: bool


@dataclass(frozen=True)
class AddressResult:
    status: Literal["resolved", "ambiguous", "unknown", "conflict"]
    candidates: tuple[AddressReading, ...]
    explanations: tuple[str, ...]


def interpret_address(
    agreement: Agreement,
    *,
    polite: bool | None = None,
    addressees: Literal["one", "multiple"] | None = None,
) -> AddressResult:
    """Filter familiar/polite address readings using explicit pragmatic hints."""
    if not isinstance(agreement, Agreement):
        raise TypeError("agreement must be Agreement")
    if polite is not None and type(polite) is not bool:
        raise TypeError("polite must be bool or None")
    if addressees not in (None, "one", "multiple"):
        raise ValueError("addressees must be one, multiple, or None")
    if agreement.person != 2:
        return AddressResult(
            "unknown",
            (),
            ("not_second_person: choose an explicitly analysed addressee role.",),
        )
    possible = (
        (AddressReading("one", False),)
        if agreement.number == "singular"
        else (
            AddressReading("one", True),
            AddressReading("multiple", False),
            AddressReading("multiple", True),
        )
    )
    readings = tuple(
        reading
        for reading in possible
        if (polite is None or reading.polite == polite)
        and (addressees is None or reading.addressees == addressees)
    )
    status = (
        "conflict"
        if not readings
        else "resolved"
        if len(readings) == 1
        else "ambiguous"
    )
    return AddressResult(
        status,
        readings,
        (
            "grammatical_vs_referential_number: second-person plural alone does not establish headcount or politeness.",
        ),
    )
