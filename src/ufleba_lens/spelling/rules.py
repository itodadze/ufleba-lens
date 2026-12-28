"""Rule catalog, references and constants; executable checks live in grammar_rules/.

Automatic families use explicit pronoun agreement, lexical adposition properties,
bounded cardinal–noun phrases and unique case-frame assignments. Noun identities
never select grammatical roles. Unresolved structures need supplied links;
animate-plural agreement requires explicit animacy evidence. The catalog counts
check variants, not independent parsers. Lexical facts live in data/lexicon/grammar.json.
"""

from dataclasses import dataclass

from ufleba_lens.lexicon.grammar import default_lexicon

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


_LEXICON = default_lexicon()
SUBJECTS = {p.form: (p.person, p.number) for p in _LEXICON.personal_pronouns}
SUBJECT_IDS = {p.form: p.identifier for p in _LEXICON.personal_pronouns}
POSTPOSITIONS = {p.form: p.case for p in _LEXICON.adpositions}
PERSONAL_HOSTS = {
    p.nonstandard_host: (p.adposition_host, p.identifier)
    for p in _LEXICON.personal_pronouns
}
CASES = ("nominative", "ergative", "dative", "genitive")
CLAUSE_BOUNDARIES = _LEXICON.clause_boundaries

RULES = (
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
        "subject.animate_plural",
        "subject_agreement",
        "Plural-subject number agreement requires explicit animacy=animate morphological evidence and a unique role. The default noun resource does not currently supply animacy; noun spelling never determines it.",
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
            f"Class-1 {role} case in {series}; automatic only when grammatical constraints license a unique role, or with supplied syntax links. Two plausible assignments remain unresolved.",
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
