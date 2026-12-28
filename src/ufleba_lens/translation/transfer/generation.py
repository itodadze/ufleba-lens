"""Realize one meaning structure; no sentence-pair or reference lookup."""

from ufleba_lens.translation.transfer.lexicon import (
    ACTIONS,
    EN_PROPERTIES,
    KA_PROPERTIES,
    en_np,
    en_number,
    ka_np,
)
from ufleba_lens.translation.transfer.models import Unsupported

_EN_MODAL = {
    "required": "must",
    "not_required": "is not required to",
    "permitted": "may",
    "not_permitted": "is not permitted to",
    "forbidden": "is forbidden to",
}
_KA_MODAL = {
    "required": ("ვალდებულია", "nominative"),
    "not_required": ("არ არის ვალდებული", "nominative"),
    "permitted": ("უფლება აქვს", "dative"),
    "not_permitted": ("არ აქვს უფლება", "dative"),
    "forbidden": ("ეკრძალება", "dative"),
}
_EN_UNITS = {
    "day": "day",
    "calendar_day": "calendar day",
    "month": "month",
    "year": "year",
}
_KA_UNITS = {
    "day": "დღის",
    "calendar_day": "კალენდარული დღის",
    "month": "თვის",
    "year": "წლის",
}


def _en_property(meaning, reference=False):
    quantifier = meaning.quantifier
    subject = (
        "it" if reference else en_np(meaning.subject, article=quantifier == "bare")
    )
    if quantifier == "all":
        subject = ("all " if meaning.subject.concept == "Goods" else "every ") + subject
    elif quantifier == "none":
        subject = "no " + subject
    copula = "are" if not reference and en_number(meaning.subject) == "plural" else "is"
    negative = "not " if meaning.property.negative else ""
    return f"{subject} {copula} {negative}{EN_PROPERTIES[meaning.property.concept][0]}"


def _ka_property(meaning, reference=False):
    subject = "იგი" if reference else ka_np(meaning.subject)
    forms = KA_PROPERTIES[meaning.property.concept]
    negative = meaning.property.negative or meaning.quantifier == "none"
    if negative:
        predicate = "არ არის " + " ".join(forms)
    elif forms[-1] == "ხარისხის":
        predicate = " ".join((*forms[:-1], "ხარისხისაა"))
    else:
        predicate = " ".join((*forms[:-1], forms[-1] + "ა"))
    prefix = {"bare": "", "all": "ყველა ", "none": "არცერთი "}[meaning.quantifier]
    return f"{prefix}{subject} {predicate}"


def _en_existence(meaning):
    subject = en_np(meaning.subject, article=False)
    plural = en_number(meaning.subject) == "plural"
    copula = "are" if plural else "is"
    if meaning.quantifier == "no_exists":
        article = "no"
    elif plural or meaning.subject.concept in {"Money", "Compensation", "Consent"}:
        article = "some"
    else:
        article = "an" if subject[0] in "aeiou" else "a"
    return f"there {copula} {article} {subject}"


def _en_modal(meaning):
    subject = en_np(meaning.subject, article=meaning.quantifier == "bare")
    if meaning.quantifier == "all":
        subject = "every " + subject
    patient = en_np(
        meaning.patient,
        article=not (
            meaning.patient.concept == "Datum" and meaning.patient.number == "plural"
        ),
    )
    phrase = f"{subject} {_EN_MODAL[meaning.modality]} {ACTIONS[meaning.action][1]} {patient}"
    if meaning.recipient:
        phrase += " to " + en_np(meaning.recipient)
    if meaning.manner:
        phrase += " without delay"
    if meaning.deadline:
        d = meaning.deadline
        unit = _EN_UNITS[d.unit] + ("s" if d.value != 1 else "")
        if d.contract_condition is not None:
            cue = "if" if d.contract_condition else "unless"
            phrase += f"; {cue} the contract provides otherwise, the deadline is {d.value} {unit} after conclusion of the contract"
        elif d.anchor is None:
            phrase += f" within {d.value} {unit}"
        else:
            raise Unsupported("This deadline anchor has no supported realization")
    return phrase


def _ka_modal(meaning):
    marker, case = _KA_MODAL[meaning.modality]
    subject = ka_np(meaning.subject, case)
    if meaning.quantifier == "all":
        if case != "nominative":
            raise Unsupported(
                "Quantified dative/ergative modal holders need additional Georgian rules"
            )
        subject = "ყველა " + subject
    arguments = []
    if meaning.recipient:
        arguments.append(ka_np(meaning.recipient, "dative"))
    arguments.append(ka_np(meaning.patient))
    d = meaning.deadline
    if d and d.contract_condition is None:
        arguments.append(f"{d.value} {_KA_UNITS[d.unit]} განმავლობაში")
    arguments.append(ACTIONS[meaning.action][0])
    if meaning.manner:
        arguments.append("დაყოვნების გარეშე")
    phrase = f"{subject} {marker} {' '.join(arguments)}"
    if d and d.contract_condition is not None:
        negative = "" if d.contract_condition else "არ "
        phrase += f", მაგრამ ხელშეკრულების დადებიდან არაუგვიანეს {d.value} კალენდარული დღისა, თუ ხელშეკრულებით სხვა რამ {negative}არის გათვალისწინებული"
    return phrase


def _clause(meaning, language, reference=False):
    if meaning.kind == "property":
        return (
            _ka_property(meaning, reference)
            if language == "ka"
            else _en_property(meaning, reference)
        )
    if meaning.kind == "existence":
        if language == "en":
            return _en_existence(meaning)
        return (
            "არ არსებობს " if meaning.quantifier == "no_exists" else "არსებობს "
        ) + ka_np(meaning.subject)
    if meaning.kind == "modal":
        return _ka_modal(meaning) if language == "ka" else _en_modal(meaning)
    raise Unsupported("Nested conditional generation is outside the grammar")


def generate(meaning, language):
    meaning.validate()
    if language not in {"ka", "en"}:
        raise ValueError("Supported target languages: ka, en")
    if meaning.kind == "conditional":
        condition = _clause(meaning.condition, language)
        reference = (
            meaning.consequent.kind == "property"
            and meaning.condition.subject == meaning.consequent.subject
        )
        consequence = _clause(meaning.consequent, language, reference)
        text = (
            f"თუ {condition}, მაშინ {consequence}"
            if language == "ka"
            else f"if {condition}, {consequence}"
        )
    else:
        text = _clause(meaning, language)
    return (text[0].upper() + text[1:] if language == "en" else text) + "."
