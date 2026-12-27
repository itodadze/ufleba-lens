"""A small consuming grammar, separate from its formula-building actions.

It recognizes noun phrases, copular properties, explicit quantifiers, a
same-subject conditional and a protection-duty frame. Content phrases use a
reviewed semantic lexicon. Unknown words, extra clauses and unsupported modal
scope fail rather than disappearing during conversion. No example IDs or gold
formulas participate in parsing.
"""

from dataclasses import asdict, dataclass

from ufleba_lens.text import normalize, tokenize

NOUNS = {
    ("ნივთი",): "Item",
    ("საქონელი",): "Goods",
    ("მოვაჭრე",): "Trader",
    ("მომხმარებელი",): "Consumer",
    ("მონაცემი",): "Datum",
    ("ხელშეკრულება",): "Contract",
    ("ელექტრონული", "კომერციის", "მონაწილე", "მხარე"): "ECommerceParty",
}
ADJECTIVES = {
    "დაზიანებული": "Damaged",
    "ნაკლიანი": "Defective",
    "უნაკლო": "DefectFree",
    "პერსონალური": "Personal",
    "მცდარი": "Incorrect",
    "არაზუსტი": "Inaccurate",
    "არასრული": "Incomplete",
}
PROPERTIES = {
    **{(form,): symbol for form, symbol in ADJECTIVES.items()},
    ("ნივთობრივად", "უნაკლო"): "MateriallyDefectFree",
    ("უფლებრივად", "უნაკლო"): "LegallyDefectFree",
    ("შეთანხმებული", "ხარისხის"): "AgreedQuality",
}
# Bound copulas are admitted only for these reviewed lexical phrases.
BOUND_PROPERTIES = {
    **{
        (*forms[:-1], forms[-1] + "ა"): symbol
        for forms, symbol in PROPERTIES.items()
        if forms[-1] != "ხარისხის"
    },
    ("შეთანხმებული", "ხარისხისაა"): "AgreedQuality",
}
ACTIONS = {
    ("დაიცვას", "პერსონალური", "მონაცემები"): "protect_personal_data",
    ("პერსონალური", "მონაცემები", "დაიცვას"): "protect_personal_data",
}
GLOSSARY = {
    "Item": "ნივთია",
    "Goods": "საქონელია",
    "Trader": "მოვაჭრეა",
    "Consumer": "მომხმარებელია",
    "Datum": "მონაცემია",
    "Contract": "ხელშეკრულებაა",
    "ECommerceParty": "ელექტრონული კომერციის მონაწილე მხარეა",
    "Damaged": "დაზიანებულია",
    "Defective": "ნაკლიანია",
    "DefectFree": "უნაკლოა",
    "Personal": "პერსონალურია",
    "Incorrect": "მცდარია",
    "Inaccurate": "არაზუსტია",
    "Incomplete": "არასრულია",
    "MateriallyDefectFree": "ნივთობრივად უნაკლოა",
    "LegallyDefectFree": "უფლებრივად უნაკლოა",
    "AgreedQuality": "შეთანხმებული ხარისხისაა",
    "ObligedTo": "პირველ არგუმენტს მეორე არგუმენტით აღნიშნული მოქმედების ვალდებულება აქვს",
    "protect_personal_data": "პერსონალური მონაცემების დაცვის მოქმედების ტიპი; არა შესრულებული მოვლენა",
}


class GrammarMismatch(ValueError):
    """Outside the controlled grammar or its reviewed vocabulary."""


class ScopeAmbiguity(GrammarMismatch):
    """Surface wording does not uniquely order a quantifier and negation."""


@dataclass(frozen=True)
class Located:
    id: int
    form: str
    start: int
    end: int


@dataclass(frozen=True)
class Phrase:
    symbols: tuple[str, ...]
    tokens: tuple[int, ...]
    start: int
    end: int
    negative: bool = False
    action: str | None = None


@dataclass(frozen=True)
class Parsed:
    construction: str
    subject: Phrase
    predicate: Phrase | None
    condition: Phrase | None
    productions: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


def _phrase(symbols, tokens, *, negative=False, action=None):
    return Phrase(
        tuple(symbols),
        tuple(t.id for t in tokens),
        tokens[0].start,
        tokens[-1].end,
        negative,
        action,
    )


def _np(tokens):
    forms = tuple(t.form for t in tokens)
    candidates = []
    for ending, symbol in NOUNS.items():
        if len(forms) < len(ending) or forms[-len(ending) :] != ending:
            continue
        modifiers = forms[: -len(ending)]
        if all(word in ADJECTIVES for word in modifiers):
            candidates.append(
                _phrase((symbol, *(ADJECTIVES[w] for w in modifiers)), tokens)
            )
    if len(candidates) != 1:
        raise GrammarMismatch("Expected one supported nominative noun phrase")
    return candidates[0]


def _vp(tokens):
    forms = tuple(t.form for t in tokens)
    if not forms:
        raise GrammarMismatch("Missing predicate")
    if forms in BOUND_PROPERTIES:
        return _phrase((BOUND_PROPERTIES[forms],), tokens)
    if forms[0] == "არის" and forms[1:] in PROPERTIES:
        return _phrase((PROPERTIES[forms[1:]],), tokens)
    if forms[:2] == ("არ", "არის") and forms[2:] in PROPERTIES:
        return _phrase((PROPERTIES[forms[2:]],), tokens, negative=True)
    for marker in (("ვალდებულია",), ("ვალდებული", "არის")):
        if forms[: len(marker)] == marker and forms[len(marker) :] in ACTIONS:
            return _phrase(("ObligedTo",), tokens, action=ACTIONS[forms[len(marker) :]])
    raise GrammarMismatch("Unsupported property, action or negation scope")


def _clause(tokens):
    candidates = []
    for split in range(1, len(tokens)):
        try:
            candidates.append((_np(tokens[:split]), _vp(tokens[split:])))
        except GrammarMismatch:
            continue
    if len(candidates) != 1:
        raise GrammarMismatch("No unique complete subject–predicate parse")
    return candidates[0]


def _reference_predicate(tokens):
    if not tokens or tokens[0].form not in {"იგი", "ის"}:
        raise GrammarMismatch(
            "The conditional needs an explicit same-subject იგი / ის reference"
        )
    return _vp(tokens[1:])


def parse(text):
    if not isinstance(text, str):
        raise TypeError("Sentence text must be a string")
    if len(text) > 1000:
        raise GrammarMismatch("Use at most 1000 characters")
    tokens = tuple(
        Located(i, normalize(t.form), t.start, t.end)
        for i, t in enumerate(tokenize(text), 1)
    )
    if not tokens or len(tokens) > 60:
        raise GrammarMismatch("Use one sentence containing 1–60 tokens")
    if tokens[-1].form == ".":
        tokens = tokens[:-1]
    if not tokens or any(t.form in {"?", "!", ";", "."} for t in tokens):
        raise GrammarMismatch("Use a single declarative sentence")
    forms = tuple(t.form for t in tokens)
    if forms[0] == "ყველა":
        subject, predicate = _clause(tokens[1:])
        if predicate.negative:
            raise ScopeAmbiguity(
                "The grammar does not resolve the scope of ყველა ... არ (not all vs all not). Use an explicit არცერთი frame when no member has the property; no scope was guessed."
            )
        return Parsed(
            "universal",
            subject,
            predicate,
            None,
            ("S → ყველა NP VP", "FOL → ∀x (NP(x) → VP(x))"),
        )
    if forms[0] == "არსებობს":
        return Parsed(
            "existential",
            _np(tokens[1:]),
            None,
            None,
            ("S → არსებობს NP", "FOL → ∃x NP(x)"),
        )
    if forms[:2] == ("არ", "არსებობს"):
        return Parsed(
            "negative_existential",
            _np(tokens[2:]),
            None,
            None,
            ("S → არ არსებობს NP", "FOL → ¬∃x NP(x)"),
        )
    if forms[0] == "არცერთი":
        subject, predicate = _clause(tokens[1:])
        if not predicate.negative or predicate.action:
            raise GrammarMismatch(
                "არცერთი requires the supported არ არის property frame"
            )
        return Parsed(
            "negative_universal",
            subject,
            predicate,
            None,
            (
                "S → არცერთი NP არ არის AP",
                "FOL → ¬∃x (NP(x) ∧ AP(x)); one concord negation",
            ),
        )
    if forms.count("თუ") == 1:
        if forms.count(",") != 1:
            raise GrammarMismatch(
                "The controlled conditional needs one clause-boundary comma"
            )
        comma = forms.index(",")
        if forms[0] == "თუ":
            subject, condition = _clause(tokens[1:comma])
            rest = tokens[comma + 1 :]
            if rest and rest[0].form == "მაშინ":
                rest = rest[1:]
            predicate = _reference_predicate(rest)
            production = "S → თუ NP VP_condition, [მაშინ] იგი VP_result"
        elif comma + 1 < len(tokens) and forms[comma + 1] == "თუ":
            subject, predicate = _clause(tokens[:comma])
            condition = _reference_predicate(tokens[comma + 2 :])
            production = "S → NP VP_result, თუ იგი VP_condition"
        else:
            raise GrammarMismatch("Unsupported conditional placement")
        return Parsed(
            "conditional",
            subject,
            predicate,
            condition,
            (production, "FOL → ∀x ((NP(x) ∧ condition(x)) → result(x))"),
        )
    subject, predicate = _clause(tokens)
    if predicate.action:
        return Parsed(
            "obligation",
            subject,
            predicate,
            None,
            (
                "S → NP ვალდებულია ACTION",
                "FOL → ∀x (NP(x) → ObligedTo(x, action_type))",
            ),
        )
    raise GrammarMismatch(
        "A bare property needs an explicit quantifier or supported generic conditional"
    )
