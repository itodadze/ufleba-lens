"""Readable views of the executable rule registry; no separate rule inventory."""

from ufleba_lens.spelling.rules import PERSONAL_HOSTS, RULES, SUBJECT_IDS

_FAMILIES = {
    "subject_agreement": "Subject–verb agreement · ქვემდებარისა და ზმნის შეთანხმება",
    "postposition_case": "Postposition case · თანდებულთან ბრუნვა",
    "personal_postposition": "Pronoun before a postposition · ნაცვალსახელის ფორმა",
    "numeral_number": "Counted noun · რიცხვითი სახელი და არსებითი სახელი",
    "clause_case": "Transitive clause case · ქვემდებარისა და ობიექტის ბრუნვა",
    "modifier_case": "Adjective–noun agreement · მსაზღვრელ-საზღვრულის შეთანხმება",
}
_CASES = {
    "nominative": ("სახელობითი", "კარგმა ნივთი", "კარგი ნივთი"),
    "ergative": ("მოთხრობითი", "კარგი ნივთმა", "კარგმა ნივთმა"),
    "dative": ("მიცემითი", "კარგმა ნივთს", "კარგ ნივთს"),
    "genitive": ("ნათესაობითი", "კარგმა ნივთის", "კარგი ნივთის"),
}


def _example(rule):
    identifier = rule.id
    if identifier == "subject.animate_plural":
        return (
            "Animate plural subject (requires explicit animacy evidence)",
            "მოვაჭრეებმა ნივთი დააბრუნა.",
            "მოვაჭრეებმა ნივთი დააბრუნეს.",
        )
    if identifier.startswith("subject."):
        pronoun = next(
            p for p, value in SUBJECT_IDS.items() if identifier == "subject." + value
        )
        bad, good = {
            "მე": ("მიიღე", "მივიღე"),
            "შენ": ("მივიღე", "მიიღე"),
            "ჩვენ": ("მივიღე", "მივიღეთ"),
            "თქვენ": ("მიიღე", "მიიღეთ"),
        }[pronoun]
        return (
            f"Agreement with {pronoun}",
            f"{pronoun} {bad} ნივთი.",
            f"{pronoun} {good} ნივთი.",
        )
    if identifier.startswith("postposition."):
        marker = identifier.split(".")[1]
        return f"Genitive before {marker}", f"მოვაჭრეს {marker}", f"მოვაჭრის {marker}"
    if identifier.startswith("personal_postposition."):
        bad, (good, _) = next(
            (bad, item)
            for bad, item in PERSONAL_HOSTS.items()
            if identifier.endswith(item[1])
        )
        return f"Pronoun form: {bad} → {good}", f"{bad} მიერ", f"{good} მიერ"
    if identifier.startswith("modifier."):
        case = identifier.split(".")[1]
        name, bad, good = _CASES[case]
        return f"Attributive adjective: {name}", bad, good
    if identifier.startswith("class1."):
        role, series = identifier.split(".")[1:]
        examples = {
            ("subject", "present_future"): (
                "მოვაჭრემ ნივთს დააბრუნებს.",
                "მოვაჭრე ნივთს დააბრუნებს.",
            ),
            ("object", "present_future"): (
                "მოვაჭრე ნივთი დააბრუნებს.",
                "მოვაჭრე ნივთს დააბრუნებს.",
            ),
            ("subject", "aorist_optative"): (
                "მოვაჭრე ნივთი დააბრუნა.",
                "მოვაჭრემ ნივთი დააბრუნა.",
            ),
            ("object", "aorist_optative"): (
                "მოვაჭრემ ნივთს დააბრუნა.",
                "მოვაჭრემ ნივთი დააბრუნა.",
            ),
        }
        return f"Class-1 {role}: {series.replace('_', ' ')}", *examples[role, series]
    if identifier == "numeral.noun_number":
        return "Singular noun after a cardinal", "სამი ნივთები", "სამი ნივთი"
    raise ValueError(f"Missing display example for grammar rule: {identifier}")


def rule_catalog():
    rows = []
    for rule in RULES:
        name, incorrect, correct = _example(rule)
        rows.append(
            {
                "ID": rule.id,
                "Rule": name,
                "Family": _FAMILIES[rule.family],
                "Incorrect": incorrect,
                "Correct": correct,
                "Coverage": (
                    "Requires explicit animacy=animate morphology; absent from the default noun resource"
                    if rule.id == "subject.animate_plural"
                    else "Automatic only with a unique grammatical role; supplied links otherwise"
                    if rule.uses_syntax_links
                    else "Automatic within documented restrictions"
                ),
                "Description": rule.description,
                "Reference": rule.reference,
            }
        )
    return rows
