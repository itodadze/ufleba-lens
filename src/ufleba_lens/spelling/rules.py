"""Rule catalog, references and constants; executable checks live in grammar_rules/.

Automatic families use explicit I/II-person pronouns, adjacent postpositions and
bounded cardinal–noun phrases.
Clear purchase/delivery objects have a bounded automatic case check. Reviewed
animate-actor/goods clauses and local adjective phrases also supply safe links.
Other structures require supplied links; first/nearest noun is never a subject
heuristic. The catalog contains check variants, not independent parsers.
"""

from dataclasses import dataclass

AGREEMENT_REFERENCE = "https://universaldependencies.org/ka/index.html"
POSTPOSITION_REFERENCE = "https://abituri.ge/learn/kartuli/3-9-tandebuli?mode=full"
CASE_REFERENCE = (
    "https://georgian.se/kartuli/GeoGrammar/05Verb/Conjugation/ConjGen/01Screeves.html"
)
NUMERAL_REFERENCE = (
    "https://api.pageplace.de/preview/DT0400.9781134316588_A25032753/"
    "preview-9781134316588_A25032753.pdf#page=45"
)


@dataclass(frozen=True)
class Rule:
    id: str
    family: str
    description: str
    reference: str
    uses_syntax_links: bool = False


SUBJECTS = {
    "მე": (1, "singular"),
    "შენ": (2, "singular"),
    "ჩვენ": (1, "plural"),
    "თქვენ": (2, "plural"),
}
SUBJECT_IDS = {
    "მე": "first_singular",
    "შენ": "second_singular",
    "ჩვენ": "first_plural",
    "თქვენ": "second_plural",
}
POSTPOSITIONS = {
    "მიერ": "genitive",
    "შესახებ": "genitive",
    "მიხედვით": "genitive",
    "გარეშე": "genitive",
    "გამო": "genitive",
    "წინაშე": "genitive",
    "მიმართ": "genitive",
    "მიუხედავად": "genitive",
    "ნაცვლად": "genitive",
    "თანახმად": "genitive",
}
PERSONAL_HOSTS = {
    "ჩემს": ("ჩემ", "first_singular"),
    "შენს": ("შენ", "second_singular"),
    "ჩვენს": ("ჩვენ", "first_plural"),
    "თქვენს": ("თქვენ", "second_plural"),
}
CASES = ("nominative", "ergative", "dative", "genitive")
CLAUSE_BOUNDARIES = {
    ".",
    "!",
    "?",
    ";",
    ":",
    ",",
    "და",
    "ან",
    "რომ",
    "თუ",
    "მაგრამ",
    "როცა",
    "რადგან",
    "როდესაც",
    "ხოლო",
}

RULES = (
    Rule(
        "goods_object.aorist_optative",
        "goods_object_case",
        "A single goods noun is the nominative object of a reviewed purchase/delivery verb with first/second-person subject agreement in aorist/optative. Ambiguous clauses are skipped.",
        CASE_REFERENCE,
    ),
    Rule(
        "numeral.noun_number",
        "numeral_number",
        "An ordinary cardinal counts a singular common noun; retain the noun's case. Up to two adjectives may intervene; spelling repairs are explicitly conditional.",
        NUMERAL_REFERENCE,
    ),
    *(
        Rule(
            "subject." + SUBJECT_IDS[word],
            "subject_agreement",
            f"Explicit {word}: subject person/number must match, including grammatical polite plural.",
            AGREEMENT_REFERENCE,
        )
        for word in SUBJECTS
    ),
    Rule(
        "subject.third_person_domain",
        "subject_agreement",
        "An unambiguous animate domain subject requires third-person number agreement in a reviewed transitive clause; inanimate heads never trigger this rule.",
        AGREEMENT_REFERENCE,
    ),
    *(
        Rule(
            "postposition." + word,
            "postposition_case",
            f"A directly preceding nominal host of {word} requires {case}.",
            POSTPOSITION_REFERENCE,
        )
        for word, case in POSTPOSITIONS.items()
    ),
    *(
        Rule(
            "personal_postposition." + identifier,
            "personal_postposition",
            "I/II-person pronominal hosts omit extra -ს before these postpositions.",
            POSTPOSITION_REFERENCE,
        )
        for _, identifier in PERSONAL_HOSTS.values()
    ),
    *(
        Rule(
            f"class1.{role}.{series}",
            "clause_case",
            f"Class-1 {role} case in {series}; uses a reviewed automatic frame or a supplied syntactic role link.",
            CASE_REFERENCE,
            True,
        )
        for role in ("subject", "object")
        for series in ("present_future", "aorist_optative")
    ),
    *(
        Rule(
            "modifier." + case,
            "modifier_case",
            f"Local or supplied attributive link with a {case} head; modifier number is not copied from its noun.",
            AGREEMENT_REFERENCE,
            True,
        )
        for case in CASES
    ),
)
RULE_BY_ID = {rule.id: rule for rule in RULES}
