"""Reusable question fields, topical concepts and conservative scope constraints."""

import re
from dataclasses import dataclass

from ufleba_lens.qa.phrasing import request_body
from ufleba_lens.text import normalize, tokenize


@dataclass(frozen=True)
class Question:
    text: str
    concepts: frozenset[str]
    active_concepts: frozenset[str]
    field: str
    explanatory: bool
    blocked_reason: str | None = None


BROAD_FIELDS = frozenset(
    {
        "definition",
        "comparison",
        "reason",
        "condition",
        "overview",
        "remedy",
        "procedure",
    }
)


def _answer_field(body, forms, active, concepts):
    field = "description"
    if re.search(
        r"რამდენ(?!ად)|რა ხან|რა ხნ|რა დრო|რა ხანგრძლივ|როდის|როდიდან|საიდან", body
    ):
        field = "duration"
    if re.search(
        r"როდიდან|საიდან|დროიდან|მომენტიდან|აითვლ|ათვლ|დაითვალ|დაიწყ|იწყებ", body
    ):
        field = "start"
    if any(w.startswith("ვინ") or w in {"ვის", "ვისი"} for w in forms):
        field = "person"
    if re.search(r"რატომ|რის გამო|რა განაპირობ", body):
        field = "reason"
    if re.search(r"შეადარე|განსხვავ|რით |შედარ", body):
        field = "comparison"
    if re.search(
        r"რა არის|რას ნიშნავს|რას გულისხმ|არსი|განმიმარტ", body
    ) and field not in {"duration", "start"}:
        field = "definition"
    if re.search(r"ჩაითვლ|ითვლებ|მიიჩნევ", body) and field != "start":
        field = "condition"
    if re.search(r"რა წეს|შეაჯამ|მიმოიხილ", body):
        field = "overview"
    if "violation" in concepts and re.search(r"როგორ |პირველი ნაბიჯი", body):
        field = "procedure"
    if (
        "defect" in concepts
        and ("request" in active or "rights" in active)
        and "proof" not in active
    ):
        field = "remedy"
    if "fee" in active and not re.search(r"რამდენ|როდის|ვად|როდიდან", body):
        field = "permission"
    if re.search(r"რა ღირს", body):
        field = "amount"
    if re.search(r"რამდენ(?:ი|ია|ს)\s+(?:ლარ|თანხ)", body):
        field = "amount"
    if re.search(r"რა საფასურ|რა ღირებულ", body) and "marketing" not in concepts:
        field = "amount"
    if re.search(r"\d+\s*დღ|ვად.*რა არის|რა არის.*ვად", body):
        field = "duration"
    if re.search(r"საწყის", body) and re.search(r"ვად|პერიოდ|მომენტ", body):
        field = "start"
    if re.search(r"სანქცი|რა ჯარიმ|ჯარიმის ოდენ|რამდენით დაჯარიმ", body):
        field = "sanction"
    return field


def _scope_reason(text, body, forms, active, concepts):
    reason = None
    if "outside_domain" in concepts:
        reason = "ეს კითხვა სცდება მოცემული სამომხმარებლო და ელექტრონული კომერციის წყაროების ფარგლებს."
    elif "contact_detail" in active or re.search(r"ტელეფონის ნომ", body):
        reason = (
            "წყაროები არ ადგენს მოთხოვნილ საკონტაქტო, ტრეკინგის ან გადასახადის დეტალს."
        )
    elif any(w in {"უკვე", "გუშინ", "ხვალ", "დღესვე"} for w in forms) or re.search(
        r"ჩამერიცხა|ჩემი კონკრეტული|ტრეკინგის ნომ|მოხდა|გააგზავნა", body
    ):
        reason = "ზოგადი წყარო ვერ ადასტურებს თქვენი კონკრეტული შეკვეთის ან გადახდის მდგომარეობას."
    elif "research" in concepts and re.search(
        r"რომელ წელს|რომელ თარიღ|რამდენი .*სულ|რამდენი .*მონაწილ", body
    ):
        reason = "ციტირებული კვლევის ამონარიდები ამ სტატისტიკას ან კვლევის თარიღს არ შეიცავს."
    elif "distance" in concepts and re.search(r"\d+\s*ლარ", text):
        reason = "ფასზე დამოკიდებული ინდივიდუალური შემთხვევა დამატებითი სამართლებრივი ფარგლების შემოწმებას მოითხოვს."
    elif "distance" in concepts and re.search(r"გასვლის შემდეგ", body):
        reason = "ვადის გასვლის შემდეგ მოთხოვნა შეიძლება დამატებით გამონაკლისებს უკავშირდებოდეს, რასაც ეს ამონარიდი ვერ ადგენს."
    elif re.search(r"ყველა შემთხვევაში|ნებისმიერ შემთხვევაში", body) or (
        "ყოველთვის" in forms
        and ("risk" in concepts or ("fee" in concepts and "marketing" not in concepts))
    ):
        reason = (
            "წყაროს პირობითი ან შეზღუდული წესი უნივერსალურ მტკიცებად ვერ განზოგადდება."
        )
    elif (
        "guarantee" in concepts
        and "replace" in active
        and "statutory" not in concepts
        and re.search(r"პირობ|პროცედურ|როგორ", body)
    ):
        reason = "ამონარიდები გარანტიის პირობების შეცვლის პროცედურას არ ადგენს."
    elif {"distance", "defect", "withdraw"} <= concepts:
        reason = "ნაკლის გამო მოთხოვნა და დისტანციური შეძენიდან უმიზეზოდ გასვლა განსხვავებული საფუძვლებია; ამ ფორმით ინდივიდუალური შემთხვევა ვერ გადაწყდება."
    elif (
        "fee" in active
        and "distance" in concepts
        and "return" in concepts
        and "money" not in active
    ):
        reason = "დაბრუნების ფანჯარა, თანხის ანაზღაურება და უკან გაგზავნის საფასური სხვადასხვა საკითხია."
    elif {"defect", "money"} <= concepts and "distance" not in concepts:
        reason = "ნაკლის გამო თანხის მოთხოვნის სრული პირობები მოცემულ ამონარიდებში არ არის დადგენილი."
    return reason


def interpret(text, normalizer, *, context=""):
    body = request_body(text)
    forms = tuple(normalize(t.form) for t in tokenize(body))
    active = normalizer(body)
    local = normalizer(text)
    concepts = normalizer(context or text) | local
    field = _answer_field(body, forms, active, concepts)
    explanatory = bool(
        re.search(
            r"რა არის|რას ნიშნავს|რას გულისხმ|განმიმარტ|შეადარე|განსხვავ|როგორ |რა უფლება|რა შემიძლია|რა ხდება|რა შესაძლებლობა|რა შემთხვევაში|რას ამბობს|რა სახელდება|რას გვეუბნება|რატომ|რის გამო|რა ითვლება|პირველი ნაბიჯი",
            body,
        )
    )
    reason = _scope_reason(text, body, forms, active, concepts)
    return Question(text, concepts, active, field, explanatory, reason)


def infer_relation(question):
    """Fill known fact slots from concepts and the requested answer field."""
    c, a, field = question.concepts, question.active_concepts, question.field
    if question.blocked_reason:
        return None
    if "consent" in c or "marketing" in c:
        if "marketing" in c and "revoke" in c and "fee" in a:
            return "marketing_fee"
        if "consent" in c and "revoke" in c and "anytime" in a:
            return "consent_anytime"
    if field in {"duration", "start"}:
        if "money" in a and "return" in a:
            return (
                "refund_start"
                if field == "start"
                else "refund_days"
                if "distance" in c
                else None
            )
        if "distance" in c and "return" in a and "money" not in a and "defect" not in c:
            if field == "start" and not a & {"product", "withdraw"}:
                return None
            return "withdrawal_start" if field == "start" else "withdrawal_days"
        if "guarantee" in c and "statutory" in c and "commercial" not in c:
            return "guarantee_years"
        if "order" in c and "confirmation" in a and not c & {"withdraw", "revoke"}:
            return "order_confirmation"
        if (
            ("deliver" in c or ("order" in c and "receive" in c))
            and "return" not in c
            and "withdraw" not in c
            and "risk" not in c
        ):
            if "contract" in c:
                from ufleba_lens.spelling.numerals import cardinal_cases

                if any(
                    t.form.isdecimal() or cardinal_cases(t.form)
                    for t in tokenize(question.text)
                ):
                    return None
            return "delivery_days"
    if (
        field == "person"
        and "proof" in c
        and "data" not in c
        and re.search(r"ინფორმაცი", question.text)
    ):
        return "information_proof"
    if {"guarantee", "commercial", "statutory", "replace"} <= c:
        return "guarantee_replaces"
    return None
