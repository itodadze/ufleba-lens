"""Consume complete controlled Georgian clauses, preserving cases and scope."""

import contextlib
import re
from dataclasses import replace

from ufleba_lens.fol.grammar import BOUND_PROPERTIES
from ufleba_lens.translation.transfer.lexicon import (
    ACTIONS,
    KA_PROPERTIES,
    check_action,
    parse_ka_np,
)
from ufleba_lens.translation.transfer.models import (
    Ambiguous,
    Deadline,
    Meaning,
    Property,
    Unsupported,
)

_MODALS = (
    (("არ", "არის", "ვალდებული"), "not_required", "nominative"),
    (("არ", "აქვს", "უფლება"), "not_permitted", "dative"),
    (("უფლება", "აქვს"), "permitted", "dative"),
    (("ვალდებული", "არის"), "required", "nominative"),
    (("ვალდებულია",), "required", "nominative"),
    (("ეკრძალება",), "forbidden", "dative"),
    (("უნდა",), "required", "ergative"),
)
_UNITS = {
    ("დღის",): "day",
    ("კალენდარული", "დღის"): "calendar_day",
    ("თვის",): "month",
    ("წლის",): "year",
}


def _property(forms):
    if forms in BOUND_PROPERTIES:
        return Property(BOUND_PROPERTIES[forms])
    for concept, phrase in KA_PROPERTIES.items():
        if forms == ("არის", *phrase):
            return Property(concept)
        if forms == ("არ", "არის", *phrase):
            return Property(concept, True)
    raise Unsupported("Unsupported copular property")


def _bare_property(forms):
    candidates = []
    for split in range(1, len(forms)):
        try:
            candidates.append(
                Meaning(
                    "property", parse_ka_np(forms[:split]), _property(forms[split:])
                )
            )
        except Unsupported:
            continue
    return _one(candidates, "subject–property parse")


def _one(values, label):
    if len(values) > 1:
        raise Ambiguous(f"Competing {label}")
    if not values:
        raise Unsupported(f"No complete supported {label}")
    return values[0]


def _arguments(forms):
    candidates = []
    with contextlib.suppress(Unsupported):
        candidates.append((parse_ka_np(forms), None))
    for split in range(1, len(forms)):
        for patient, recipient in (
            (forms[:split], forms[split:]),
            (forms[split:], forms[:split]),
        ):
            try:
                candidates.append(
                    (parse_ka_np(patient), parse_ka_np(recipient, "dative"))
                )
            except Unsupported:
                continue
    return _one(candidates, "patient/recipient case assignment")


def _deadline(forms):
    deadline, manner = None, None
    # This qualifier modifies the deadline, not the underlying delivery duty.
    if "მაგრამ" in forms:
        index = forms.index("მაგრამ")
        if index == 0 or forms[index - 1] != ",":
            raise Unsupported("Unsupported deadline boundary")
        suffix = " ".join(forms[index + 1 :])
        match = re.fullmatch(
            r"ხელშეკრულების დადებიდან არაუგვიანეს (\d+) კალენდარული დღისა , თუ ხელშეკრულებით სხვა რამ (არ )?არის გათვალისწინებული",
            suffix,
        )
        if not match:
            raise Unsupported("Unsupported deadline condition or starting point")
        deadline = Deadline(
            int(match[1]), "calendar_day", "contract_conclusion", not bool(match[2])
        )
        forms = forms[: index - 1]
    else:
        candidates = []
        for i, word in enumerate(forms):
            if not word.isdecimal():
                continue
            for unit, concept in _UNITS.items():
                end = i + len(unit) + 2
                if forms[i + 1 : end] == (*unit, "განმავლობაში"):
                    candidates.append((i, end, Deadline(int(word), concept)))
        if len(candidates) > 1:
            raise Unsupported("Multiple deadline quantities are outside this grammar")
        if candidates:
            start, end, deadline = candidates[0]
            forms = (*forms[:start], *forms[end:])
    if forms[-2:] == ("დაყოვნების", "გარეშე"):
        manner = "without_delay"
        forms = forms[:-2]
    return forms, deadline, manner


def _modal(forms):
    candidates = []
    for marker, modality, case in _MODALS:
        for i in range(1, len(forms) - len(marker) + 1):
            if forms[i : i + len(marker)] != marker:
                continue
            try:
                subject = parse_ka_np(forms[:i], case)
                body, deadline, manner = _deadline(forms[i + len(marker) :])
                verbs = [
                    (j, concept)
                    for j, word in enumerate(body)
                    for concept, (verb, *_) in ACTIONS.items()
                    if word == verb
                ]
                if len(verbs) != 1:
                    raise Unsupported("Expected one supported third-person action")
                j, action = verbs[0]
                patient, recipient = _arguments((*body[:j], *body[j + 1 :]))
                meaning = Meaning(
                    "modal",
                    subject,
                    action=action,
                    patient=patient,
                    recipient=recipient,
                    modality=modality,
                    deadline=deadline,
                    manner=manner,
                )
                meaning.validate()
                check_action(meaning)
                candidates.append(meaning)
            except Unsupported:
                continue
    return _one(candidates, "normative action parse")


def _clause(forms):
    candidates = []
    for parser in (_modal, _bare_property):
        try:
            candidates.append(parser(forms))
        except Unsupported:
            continue
    return _one(candidates, "clause parse")


def parse(forms):
    forms = tuple(forms)
    if not forms:
        raise Unsupported("Empty sentence")
    if any(forms[i : i + 2] == ("არ", "უნდა") for i in range(len(forms) - 1)):
        raise Ambiguous(
            "არ უნდა needs explicit modal/negation scope; no reading was chosen"
        )
    if forms[0] == "ყველა":
        result = _clause(forms[1:])
        if result.subject.number != "singular":
            raise Unsupported("The Georgian universal frame uses a singular nominal")
        if (result.property and result.property.negative) or result.modality in {
            "not_required",
            "not_permitted",
        }:
            raise Ambiguous(
                "Quantifier/negation scope is unresolved: not all versus all not"
            )
        return replace(result, quantifier="all").validate()
    if forms[0] == "არსებობს" or forms[:2] == ("არ", "არსებობს"):
        negative = forms[0] == "არ"
        subject = parse_ka_np(forms[2:] if negative else forms[1:])
        return Meaning(
            "existence", subject, quantifier="no_exists" if negative else "exists"
        ).validate()
    if forms[0] == "არცერთი":
        result = _bare_property(forms[1:])
        if not result.property.negative:
            raise Unsupported("The none frame needs explicit negative concord")
        return replace(
            result, quantifier="none", property=replace(result.property, negative=False)
        ).validate()
    if forms.count("თუ") == 1 and forms.count(",") == 1:
        comma = forms.index(",")
        if forms[0] == "თუ":
            condition = _bare_property(forms[1:comma])
            tail = forms[comma + 1 :]
            if tail and tail[0] == "მაშინ":
                tail = tail[1:]
            if tail and tail[0] in {"იგი", "ის"}:
                consequent = replace(
                    _bare_property((*_subject_forms(condition.subject), *tail[1:])),
                    subject=condition.subject,
                )
            else:
                consequent = _clause(tail)
        elif forms[comma + 1 : comma + 2] == ("თუ",):
            consequent = _clause(forms[:comma])
            tail = forms[comma + 2 :]
            if not tail or tail[0] not in {"იგი", "ის"}:
                raise Unsupported(
                    "Trailing if needs an explicit same-subject reference"
                )
            condition = _bare_property((*_subject_forms(consequent.subject), *tail[1:]))
        else:
            raise Unsupported("Unsupported conditional arrangement")
        return Meaning(
            "conditional", condition=condition, consequent=consequent
        ).validate()
    return _clause(forms).validate()


def _subject_forms(subject):
    from ufleba_lens.translation.transfer.lexicon import ka_np

    return tuple(ka_np(subject).split())
