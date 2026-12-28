"""Named evidence compositions with explicit premises and bounded conclusions.

Only consent specialization derives a scoped right. Comparisons/syntheses are
labelled separately; none calculates a calendar deadline or asserts an event.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CompositionRule:
    identifier: str
    kind: str
    expected: tuple[tuple[str, bool | str | None], ...]
    scope: str
    conclusion: str


RULES = {
    "marketing_control": CompositionRule(
        "marketing_consent_and_withdrawal_control",
        "scoped_inference",
        (
            ("marketing_consent", True),
            ("consent_anytime", True),
            ("consent_same_form", True),
            ("marketing_fee", False),
        ),
        "direct_marketing",
        "პირდაპირი მარკეტინგისთვის თანხმობა საჭიროა; მისი გამოხმობა შესაძლებელია ნებისმიერ დროს, იმავე ფორმით და საფასურის გარეშე.",
    ),
    "commercial_duration": CompositionRule(
        "statutory_duration_survives_additional_commercial_guarantee",
        "scoped_inference",
        (
            ("commercial_additional_protection", True),
            ("guarantee_replaces", False),
            ("guarantee_years", None),
        ),
        "source_snapshot_guarantee_protection",
        "მოცემული წყაროების მიხედვით, კომერციული გარანტია დამატებითი დაცვაა და კანონისმიერ {guarantee_years}-წლიან გარანტიას არ ანაცვლებს.",
    ),
    "free_original_form": CompositionRule(
        "consent_scope_specialization_and_conjunction",
        "scoped_inference",
        (
            ("consent_anytime", True),
            ("consent_same_form", True),
            ("marketing_fee", False),
        ),
        "direct_marketing",
        "პირდაპირი მარკეტინგის თანხმობის გამოხმობა შეიძლება იმავე ფორმით და საფასურის გარეშე.",
    ),
    "guarantee_protection": CompositionRule(
        "commercial_guarantee_preserves_statutory_protection",
        "evidence_synthesis",
        (
            ("guarantee_replaces", False),
            ("guarantee_years", None),
            ("guarantee_restriction_invalid", True),
        ),
        "commercial_and_statutory_guarantees",
        "კომერციული გარანტია კანონისმიერ გარანტიას არ ანაცვლებს; კანონით დადგენილი უფლებების შემზღუდველი პირობა ბათილია. კანონისმიერი გარანტიის ხანგრძლივობა იხილეთ ზემოთ მოყვანილ მტკიცებულებაში.",
    ),
    "proof_burdens": CompositionRule(
        "distinguish_scoped_burdens_of_proof",
        "scoped_comparison",
        (("withdrawal_proof", "consumer"), ("information_proof", "trader")),
        "withdrawal_exercise_vs_information_compliance",
        "მტკიცების ტვირთი საკითხზეა დამოკიდებული: უარის თქმის უფლების განხორციელებას მომხმარებელი ამტკიცებს, ხოლო ჩამოთვლილი ინფორმაციის მიწოდების მოთხოვნების შესრულებას — მოვაჭრე. ეს არ არის ყველა დავისთვის ერთიანი წესი.",
    ),
    "risk_cases": CompositionRule(
        "distinguish_handover_and_consumer_arranged_carrier",
        "scoped_comparison",
        (("handover_risk", "consumer_handover"), ("carrier_risk", "carrier_handover")),
        "accidental_loss_or_damage",
        "განასხვავეთ ორი შემთხვევა: სხვა შეთანხმების არარსებობისას — მომხმარებლისთვის გადაცემა; მომხმარებლის დავალებით გადამზიდავის მიერ გაგზავნისას — გადამზიდავისთვის მიწოდება. მხოლოდ შეკვეთის განთავსება ამ ციტატებით რისკის გადასვლას არ ადგენს.",
    ),
    "agency_periods": CompositionRule(
        "separate_investigation_and_appeal_clocks",
        "scoped_comparison",
        (
            ("agency_initial_months", None),
            ("agency_extension_months", None),
            ("agency_appeal_days", None),
        ),
        "agency_procedure_snapshot",
        "საქმის შესწავლისა და სასამართლოში გასაჩივრების ვადებს განსხვავებული ათვლის მოვლენები აქვს. გაგრძელების ზღვარი ავტომატურად არ ემატება საწყის ვადას; ეს პასუხი კონკრეტული საქმის საბოლოო თარიღს არ ითვლის.",
    ),
}


def composition_for(relations):
    requested = set(relations)
    return next(
        (name for name, rule in RULES.items() if set(dict(rule.expected)) <= requested),
        None,
    )


def compose(name, parts):
    if name not in RULES:
        return None
    rule = RULES[name]
    resolved = {p["relation"]: p for p in parts if p["status"] == "resolved"}
    for relation, expected in rule.expected:
        if relation not in resolved:
            return None
        actual = resolved[relation]["value"]
        if expected is not None and (
            type(actual) is not type(expected) or actual != expected
        ):
            return None
        if expected is None and (type(actual) is not int or actual < 1):
            return None
    steps = [
        {
            "relation": relation,
            "value": resolved[relation]["value"],
            "answer": resolved[relation]["answer"],
            "passage_ids": sorted(
                {e["passage"]["id"] for e in resolved[relation]["evidence"]}
            ),
        }
        for relation, _ in rule.expected
    ]
    return {
        "rule": rule.identifier,
        "kind": rule.kind,
        "premises": [r for r, _ in rule.expected],
        "scope": rule.scope,
        "conclusion": rule.conclusion.format(
            **{r: resolved[r]["value"] for r, _ in rule.expected}
        ),
        "steps": steps,
    }
