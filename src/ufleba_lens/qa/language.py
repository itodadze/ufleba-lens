"""Conservative Georgian intent patterns for the supported question families.

This is a small vocabulary-based planner, not a general dependency parser.
Conjoined clauses are checked separately so an unsupported second request does
not disappear. Consent and purchase-withdrawal scopes are kept distinct.
"""

import re
from dataclasses import dataclass

from ufleba_lens.qa.composition import composition_for
from ufleba_lens.text import normalize, tokenize


@dataclass(frozen=True)
class Request:
    text: str
    relation: str | None


@dataclass(frozen=True)
class Plan:
    requests: tuple[Request, ...]
    composition: str | None = None


def words(text):
    return tuple(normalize(t.form) for t in tokenize(text))


def has(forms, *stems):
    return any(word.startswith(stem) for word in forms for stem in stems)


def validate_text(text):
    if not isinstance(text, str):
        raise TypeError("Expected text")
    if len(text) > 1500:
        raise ValueError("Use at most 1500 characters")
    return text.strip()


def relations_for_clause(text, *, context=""):
    local, whole = words(text), words(context or text)
    marketing = has(local, "მარკეტინგ", "სარეკლამ") or (
        has(whole, "მარკეტინგ", "სარეკლამ")
        and has(local, "თანხმობ", "მისი", "გამოხმ", "გამოვიხმ")
    )
    consent = has(local, "თანხმობ") or (
        has(whole, "თანხმობ") and has(local, "მისი", "გამოხმ", "გამოვიხმ")
    )
    distance = has(whole, "დისტანც", "ონლაინ")
    start = has(local, "როდიდან", "ათვლ", "იწყებ", "დაწყ")
    fee = has(local, "საფასურ", "ფასიან", "უფასო")
    revoke = has(local, "გამოხმ", "გამოვიხმ", "გამოიხმ", "გაუქმ", "გამოვითხოვ")
    same = has(local, "იმავე") and has(local, "ფორმ")
    if has(local, "პენსი", "ბანკ", "სესხ", "სამედიცინო", "დაზღვევ"):
        return ()
    if has(local, "გუშინ", "ხვალ", "პარასკევ"):
        return ()  # Rules do not establish whether a particular event occurred.
    if has(local, "მტკიც", "ამტკიც"):
        relations = []
        if has(local, "უარ", "გასვლ", "გამოვიყენ"):
            relations.append("withdrawal_proof")
        if has(local, "ინფორმაცი"):
            relations.append("information_proof")
        if relations:
            return tuple(relations)
    if has(local, "რისკ"):
        if has(local, "ყოველთვის", "ყველა"):
            return ()
        if has(local, "გადამზიდავ"):
            return ("carrier_risk",) if has(local, "დავალებ") else ()
        return ("handover_risk",) if has(local, "გადაცემ", "ჩაბარებ") else ()
    if has(whole, "სააგენტო"):
        if has(local, "ჯარიმ") and has(local, "შესრულ", "ათავისუფლ"):
            return ("penalty_compliance",)
        if has(local, "გასაჩივრ", "გასაჩივრდ"):
            return ("agency_appeal_days",)
        if has(local, "სასამართლო", "არბიტრაჟ", "მედიაცი"):
            return ("alternative_disputes",)
        if has(local, "შესწავლ", "გაგრძელ"):
            relations = []
            if has(local, "საწყის", "იწყებ", "შეისწავლის"):
                relations.append("agency_initial_months")
            if has(local, "გაგრძელ", "ზღვარ"):
                relations.append("agency_extension_months")
            return tuple(relations)
    if (
        has(local, "ინფორმაცი", "ხელშეკრულებ")
        and has(local, "ელექტრონულ")
        and has(local, "შენახ", "შევინახ")
    ):
        return ("electronic_storage",)
    if (
        has(local, "პერსონალურ")
        and has(local, "მონაცემ")
        and has(local, "დაცვ", "დაიცვ")
    ):
        return ("personal_data_duty",)
    if consent or (marketing and revoke):
        if has(local, "ყოველთვის", "ყველა", "ნებისმიერი") and fee:
            return ()
        if marketing and same and fee and revoke:
            return ("consent_anytime", "consent_same_form", "marketing_fee")
        if fee:
            return ("marketing_fee",) if marketing and revoke else ()
        if same:
            return ("consent_same_form",)
        if has(local, "ნებისმიერ") and has(local, "დრო"):
            return ("consent_anytime",)
        if marketing and not revoke:
            return ("marketing_consent",)
        return ()
    if has(local, "გარანტ"):
        if has(local, "კომერციულ") and has(local, "დამატებით") and has(local, "დაცვ"):
            return ("commercial_additional_protection",)
        if has(local, "კომერციულ") and has(local, "ბათილ", "ზღუდ", "შემზღუდ"):
            return ("guarantee_restriction_invalid",)
        if has(local, "კომერციულ") and has(local, "ანაცვლ", "ჩაანაცვლ"):
            return ("guarantee_replaces",)
        if has(local, "კანონისმიერ") and not has(local, "კომერციულ"):
            return ("guarantee_years",)
        return ()
    if has(local, "ნაკლ", "დაზიან", "წუნ"):
        if has(local, "უმნიშვნელ") and has(local, "უარ", "ვთქვ", "თქვ"):
            if distance:
                return ()  # Defect remedies and no-reason withdrawal are distinct.
            return ("minor_defect_cancellation",)
        if "6" in local and has(local, "შემდეგ") and has(local, "მტკიც", "ამტკიც"):
            return ("late_defect_burden",)
        return ()
    if has(local, "სააგენტო") and has(local, "მიმართ"):
        return ("complaint_years",)
    if has(local, "შეკვეთ"):
        if fee or has(local, "გაუქმ", "უარ"):
            return ()  # Receipt acknowledgment is not cancellation acknowledgment.
        if has(local, "შეცდომ", "გამოსწორ", "გასწორ"):
            return ("order_correction",)
        if has(local, "დადასტურ", "დაადასტურ"):
            return ("order_confirmation",)
        return ()
    if has(local, "თანხ") and has(local, "დაბრუნ", "დაუბრუნ", "დამიბრუნ", "დაბრუნდ"):
        if not distance:
            return ()
        return ("refund_start" if start else "refund_days",)
    if distance and has(local, "გასვლის") and has(local, "შემდეგ"):
        return ()  # An expired window may involve exceptions outside this excerpt.
    if distance and start:
        return ("withdrawal_start",)
    if distance and has(local, "გასვლ", "უარ", "დაბრუნ", "დისტანც"):
        return ("withdrawal_days",)
    if has(local, "მიწოდებ") and has(local, "ვადა", "დღე", "რამდენ"):
        if (
            has(local, "ხელშეკრულებ")
            and any(w.isdecimal() for w in local)
            and "თუ ხელშეკრულებით სხვა რამ არ არის გათვალისწინებული" not in text
        ):
            return ()
        return ("delivery_days",)
    return ()


def plan_question(text):
    text = validate_text(text)
    clauses = [
        s.strip() for s in re.split(r"\s+(?:და|ასევე|ხოლო)\s+|;", text) if s.strip()
    ]
    requests = []
    for clause in clauses:
        relations = relations_for_clause(clause, context=text)
        requests.extend(
            Request(clause, relation) for relation in (relations or (None,))
        )
    composition = composition_for(r.relation for r in requests)
    return Plan(tuple(requests or [Request(text, None)]), composition)
