"""Controlled English analysis; articles, agreement and operators are consumed."""

import contextlib
import re
from dataclasses import replace

from ufleba_lens.translation.transfer.lexicon import (
    ACTIONS,
    EN_PROPERTIES,
    check_action,
    en_np,
    en_number,
    parse_en_np,
)
from ufleba_lens.translation.transfer.models import (
    Ambiguous,
    Deadline,
    Meaning,
    Property,
    Unsupported,
)

_MODALS = (
    (("is", "not", "required", "to"), "not_required"),
    (("is", "not", "permitted", "to"), "not_permitted"),
    (("is", "forbidden", "to"), "forbidden"),
    (("is", "required", "to"), "required"),
    (("has", "the", "right", "to"), "permitted"),
    (("must", "not"), "forbidden"),
    (("must",), "required"),
    (("may",), "permitted"),
)
_UNITS = {
    ("day",): "day",
    ("days",): "day",
    ("calendar", "day"): "calendar_day",
    ("calendar", "days"): "calendar_day",
    ("month",): "month",
    ("months",): "month",
    ("year",): "year",
    ("years",): "year",
}


def _one(values, label):
    if len(values) > 1:
        raise Ambiguous(f"Competing {label}")
    if not values:
        raise Unsupported(f"No complete supported {label}")
    return values[0]


def _property(forms):
    if not forms or forms[0] not in {"is", "are"}:
        raise Unsupported("Expected a copular property")
    rest = forms[1:]
    negative = bool(rest and rest[0] == "not")
    if negative:
        rest = rest[1:]
    for concept, phrases in EN_PROPERTIES.items():
        if " ".join(rest) in phrases:
            return Property(concept, negative)
    raise Unsupported("Unknown property or unconsumed modifier")


def _bare_property(forms, *, article=True):
    candidates = []
    for split in range(1, len(forms)):
        try:
            subject = parse_en_np(forms[:split], article=article)
            prop = _property(forms[split:])
            expected = "are" if en_number(subject) == "plural" else "is"
            if forms[split] != expected:
                raise Unsupported("Copula and noun number do not agree")
            candidates.append(Meaning("property", subject, prop))
        except Unsupported:
            continue
    return _one(candidates, "subject–property parse")


def _patient(forms):
    # Personal data and similar objects may have a canonical bare article form.
    candidates = []
    for article in (True, False):
        try:
            candidates.append(parse_en_np(forms, article=article))
        except Unsupported:
            continue
    return _one(candidates, "object phrase")


def _arguments(forms):
    candidates = []
    with contextlib.suppress(Unsupported):
        candidates.append((_patient(forms), None))
    for split, word in enumerate(forms):
        if word != "to":
            continue
        try:
            candidates.append(
                (_patient(forms[:split]), parse_en_np(forms[split + 1 :]))
            )
        except Unsupported:
            continue
    return _one(candidates, "object/recipient assignment")


def _deadline(forms):
    deadline, manner = None, None
    if ";" in forms:
        i = forms.index(";")
        match = re.fullmatch(
            r"(unless|if) the contract provides otherwise , the deadline is (\d+) calendar (day|days) after conclusion of the contract",
            " ".join(forms[i + 1 :]),
        )
        if not match:
            raise Unsupported("Unknown scoped deadline clause")
        value = int(match[2])
        if (value == 1) != (match[3] == "day"):
            raise Unsupported("Deadline unit does not agree with its value")
        deadline = Deadline(
            value, "calendar_day", "contract_conclusion", match[1] == "if"
        )
        forms = forms[:i]
    else:
        candidates = []
        for i, word in enumerate(forms):
            if word != "within" or i + 1 >= len(forms) or not forms[i + 1].isdecimal():
                continue
            unit = forms[i + 2 :]
            if unit not in _UNITS:
                raise Unsupported("Unsupported deadline unit or unconsumed time anchor")
            value = int(forms[i + 1])
            if (value == 1) != (unit[-1] in {"day", "month", "year"}):
                raise Unsupported("Deadline unit does not agree with its value")
            candidates.append((i, Deadline(value, _UNITS[unit])))
        if len(candidates) > 1:
            raise Unsupported("Multiple deadline quantities")
        if candidates:
            i, deadline = candidates[0]
            forms = forms[:i]
    if forms[-2:] == ("without", "delay"):
        forms = forms[:-2]
        manner = "without_delay"
    return forms, deadline, manner


def _modal(forms):
    candidates = []
    for marker, modality in _MODALS:
        for i in range(1, len(forms) - len(marker) + 1):
            if forms[i : i + len(marker)] != marker:
                continue
            try:
                subject = parse_en_np(forms[:i])
                body, deadline, manner = _deadline(forms[i + len(marker) :])
                for action, (_, english, *_) in ACTIONS.items():
                    verb = tuple(english.split())
                    if body[: len(verb)] != verb:
                        continue
                    patient, recipient = _arguments(body[len(verb) :])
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
    if forms[2:4] == ("may", "not") or any(
        forms[i : i + 2] == ("may", "not") for i in range(len(forms) - 1)
    ):
        raise Ambiguous(
            "May not can express permission denial or possibility; use is not permitted to"
        )
    if forms[0] in {"every", "each", "all", "no"}:
        negative = forms[0] == "no"
        body = forms[1:]
        candidates = []
        # Reuse complete bare productions after restoring their canonical article.
        for parser in (_bare_property, _modal):
            try:
                candidates.append(parser(("the", *body)))
            except Unsupported:
                continue
        result = _one(candidates, "quantified clause")
        if forms[0] in {"every", "each"} and (
            result.subject.number != "singular" or result.subject.concept == "Goods"
        ):
            raise Unsupported("Every/each needs a singular count noun")
        if forms[0] == "all" and en_number(result.subject) != "plural":
            raise Unsupported("All needs the supported plural noun frame")
        if (result.property and result.property.negative) or result.modality in {
            "not_required",
            "not_permitted",
        }:
            raise Ambiguous("Quantifier/negation scope is outside this grammar")
        if negative and result.kind != "property":
            raise Unsupported("No modal quantifier frame is supported")
        return replace(
            result,
            quantifier="none" if negative else "all",
            subject=replace(result.subject, number="singular"),
        ).validate()
    if forms[:2] in {("there", "is"), ("there", "are")}:
        rest = forms[2:]
        negative = bool(rest and rest[0] == "no")
        article = None
        if negative:
            rest = rest[1:]
        elif rest and rest[0] in {"a", "an", "some"}:
            article = rest[0]
            rest = rest[1:]
        subject = parse_en_np(rest, article=False)
        singular_count = en_number(subject) == "singular" and subject.concept not in {
            "Money",
            "Compensation",
            "Consent",
        }
        if not negative:
            if singular_count and article not in {"a", "an"}:
                raise Unsupported(
                    "A singular count noun needs an indefinite article in this existential frame"
                )
            if article in {"a", "an"} and (
                not singular_count or (article == "an") != (rest[0][0] in "aeiou")
            ):
                raise Unsupported("Existential article and noun do not agree")
        if forms[1] != ("are" if en_number(subject) == "plural" else "is"):
            raise Unsupported("Existential copula and noun number disagree")
        return Meaning(
            "existence", subject, quantifier="no_exists" if negative else "exists"
        ).validate()
    if forms.count("if") == 1 and ";" not in forms:
        i = forms.index("if")
        if i == 0:
            if forms.count(",") != 1:
                raise Unsupported("Initial if requires one clause-boundary comma")
            comma = forms.index(",")
            condition = _bare_property(forms[1:comma])
            tail = forms[comma + 1 :]
            if tail and tail[0] == "then":
                tail = tail[1:]
            if tail and tail[0] == "it":
                tail = (*en_np(condition.subject).split(), *tail[1:])
            consequent = _clause(tail)
        else:
            consequent = _clause(forms[: i - 1] if forms[i - 1] == "," else forms[:i])
            tail = forms[i + 1 :]
            if not tail or tail[0] != "it":
                raise Unsupported(
                    "Trailing if requires the explicit same-subject it reference"
                )
            condition = _bare_property((*en_np(consequent.subject).split(), *tail[1:]))
        return Meaning(
            "conditional", condition=condition, consequent=consequent
        ).validate()
    return _clause(forms).validate()
