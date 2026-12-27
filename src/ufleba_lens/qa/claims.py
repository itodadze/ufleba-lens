"""Interpret short declarative atoms; abstain on unsupported scope or wording."""

import re
from dataclasses import dataclass

from ufleba_lens.qa.facts import RELATIONS
from ufleba_lens.qa.language import has, relations_for_clause, words

_NUMBERS = {
    "ერთი": 1,
    "ორი": 2,
    "სამი": 3,
    "ხუთი": 5,
    "ექვსი": 6,
    "ათი": 10,
    "თოთხმეტი": 14,
    "ოცდაათი": 30,
}


@dataclass(frozen=True)
class Claim:
    relation: str
    expected: bool | int | str
    negated: bool = False


def parse_claim(text, *, context=""):
    forms = words(text)
    relations = relations_for_clause(text, context=context)
    if len(relations) != 1 or "?" in text:
        return None
    relation = relations[0]
    rule = RELATIONS[relation]
    if re.search(
        r"არ არის (?:მართალი|სწორი)|არასწორია|\b(?:ამტკიცებს|ამბობს|ალბათ|შესაძლოა)\b",
        text,
    ):
        return None
    if has(
        forms, "ყოველთვის", "ყველანაირ", "ყველა", "მხოლოდ", "თუმცა", "მაგრამ", "რადგან"
    ):
        return None
    if rule.unit:
        # Conditional delivery rules must not verify an unconditional promise.
        if relation == "delivery_days" and not (
            "თუ ხელშეკრულებით სხვა რამ არ არის გათვალისწინებული" in text
            or has(forms, "ნაგულისხმევ")
        ):
            return None
        values = [
            int(f) if f.isdecimal() else _NUMBERS[f]
            for f in forms
            if f.isdecimal() or f in _NUMBERS
        ]
        unit_ok = (
            has(forms, "დღე", "დღის", "დღეში")
            if rule.unit == "days"
            else has(forms, "წელ", "წლის")
        )
        if (
            len(values) != 1
            or not unit_ok
            or has(forms, "ნაკლებ", "მეტ", "მინიმუმ", "კვირ", "მხოლოდ")
        ):
            return None
        body = text.replace("თუ ხელშეკრულებით სხვა რამ არ არის გათვალისწინებული", "")
        negated = bool(
            re.search(
                r"არ არის\s+(?:\d+|ერთი|ორი|სამი|ხუთი|ექვსი|ათი|თოთხმეტი|ოცდაათი)|(?:დღე|წელი) არ არის",
                body,
            )
        )
        if "არ" in words(body) and not negated:
            return None
        return Claim(relation, values[0], negated)
    if relation == "guarantee_replaces":
        if "არ ანაცვლებს" in text:
            return Claim(relation, False)
        if "ანაცვლებს" in text:
            return Claim(relation, True)
    elif relation == "marketing_consent":
        if re.search(
            r"(?:აუცილებელი|საჭირო) არ არის|არ არის (?:აუცილებელი|საჭირო)|არ მოითხოვება",
            text,
        ):
            return Claim(relation, False)
        if has(forms, "აუცილებელია", "საჭიროა", "მოითხოვება") and "არ" not in forms:
            return Claim(relation, True)
    elif relation == "marketing_fee":
        if "არ" in forms:
            return None
        if has(forms, "უფასო", "დაუშვებელი", "აკრძალულ"):
            return Claim(relation, False)
        if has(forms, "ფასიან", "დასაშვებ"):
            return Claim(relation, True)
    elif relation in {
        "consent_anytime",
        "consent_same_form",
        "order_correction",
        "minor_defect_cancellation",
    }:
        if re.search(
            r"არ (?:აქვს უფლება|შეიძლება|შეუძლია|არის ვალდებული)|შეუძლებელია", text
        ):
            return Claim(relation, False)
        if (
            has(forms, "შეუძლია", "შეიძლება", "შესაძლებელია", "ვალდებულია", "უნდა")
            or "უფლება აქვს" in text
        ):
            return Claim(relation, True)
    elif (
        relation == "order_confirmation"
        and has(forms, "დაუყოვნებლივ")
        and "არ" not in forms
    ):
        return Claim(relation, "immediately")
    return None
