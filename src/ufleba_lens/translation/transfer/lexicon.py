"""Reviewed bilingual senses; case forms come from the existing noun FST.

The lexicon maps semantic concepts and short phrases, not complete sentences.
Actions deliberately cover third-person normative frames; unsupported senses
and tenses are not guessed. Definiteness uses canonical English articles.
"""

from dataclasses import dataclass
from functools import lru_cache

from ufleba_lens.fol.grammar import PROPERTIES
from ufleba_lens.morphology.nouns.fst import NounEntry, NounFST
from ufleba_lens.translation.transfer.models import Ambiguous, Nominal, Unsupported


@dataclass(frozen=True)
class Noun:
    lemma: str
    stem: str
    alternate: str
    inflection_class: str
    english: str
    english_plural: str
    prefix: tuple[str, ...] = ()
    english_collective: bool = False


NOUNS = {
    "Item": Noun("ნივთი", "ნივთ", "ნივთ", "consonant_stable", "item", "items"),
    "Goods": Noun(
        "საქონელი",
        "საქონელ",
        "საქონლ",
        "consonant_syncopating",
        "goods",
        "goods",
        english_collective=True,
    ),
    "Trader": Noun(
        "მოვაჭრე", "მოვაჭრე", "მოვაჭრ", "vowel_e_truncating", "trader", "traders"
    ),
    "Consumer": Noun(
        "მომხმარებელი",
        "მომხმარებელ",
        "მომხმარებლ",
        "consonant_syncopating",
        "consumer",
        "consumers",
    ),
    "Seller": Noun(
        "გამყიდველი", "გამყიდველ", "გამყიდველ", "consonant_stable", "seller", "sellers"
    ),
    "Buyer": Noun(
        "მყიდველი", "მყიდველ", "მყიდველ", "consonant_stable", "buyer", "buyers"
    ),
    "Datum": Noun(
        "მონაცემი", "მონაცემ", "მონაცემ", "consonant_stable", "datum", "data"
    ),
    "Money": Noun(
        "თანხა",
        "თანხა",
        "თანხ",
        "vowel_a_truncating",
        "money",
        "money",
        english_collective=True,
    ),
    "Compensation": Noun(
        "ანაზღაურება",
        "ანაზღაურება",
        "ანაზღაურებ",
        "vowel_a_truncating",
        "compensation",
        "compensation",
        english_collective=True,
    ),
    "Consent": Noun(
        "თანხმობა",
        "თანხმობა",
        "თანხმობ",
        "vowel_a_truncating",
        "consent",
        "consent",
        english_collective=True,
    ),
    "Contract": Noun(
        "ხელშეკრულება",
        "ხელშეკრულება",
        "ხელშეკრულებ",
        "vowel_a_truncating",
        "contract",
        "contracts",
    ),
    "Order": Noun(
        "შეკვეთა", "შეკვეთა", "შეკვეთ", "vowel_a_truncating", "order", "orders"
    ),
    "Error": Noun(
        "შეცდომა", "შეცდომა", "შეცდომ", "vowel_a_truncating", "error", "errors"
    ),
    "Refund": Noun(
        "დაბრუნება",
        "დაბრუნება",
        "დაბრუნებ",
        "vowel_a_truncating",
        "refund",
        "refunds",
        ("თანხის",),
    ),
    "OrderReceipt": Noun(
        "მიღება",
        "მიღება",
        "მიღებ",
        "vowel_a_truncating",
        "receipt of the order",
        "receipts of the order",
        ("შეკვეთის",),
    ),
    "ECommerceParty": Noun(
        "მხარე",
        "მხარე",
        "მხარ",
        "vowel_e_truncating",
        "e-commerce party",
        "e-commerce parties",
        ("ელექტრონული", "კომერციის", "მონაწილე"),
    ),
    "Provider": Noun(
        "მიმწოდებელი",
        "მიმწოდებელ",
        "მიმწოდებლ",
        "consonant_syncopating",
        "service provider",
        "service providers",
        ("მომსახურების",),
    ),
    "Recipient": Noun(
        "მიმღები",
        "მიმღებ",
        "მიმღებ",
        "consonant_stable",
        "service recipient",
        "service recipients",
        ("მომსახურების",),
    ),
}
MODIFIERS = {
    "Damaged": ("დაზიანებული", "damaged"),
    "Defective": ("ნაკლიანი", "defective"),
    "DefectFree": ("უნაკლო", "defect-free"),
    "Personal": ("პერსონალური", "personal"),
    "Incorrect": ("მცდარი", "incorrect"),
    "Inaccurate": ("არაზუსტი", "inaccurate"),
    "Incomplete": ("არასრული", "incomplete"),
    "ContractConforming": (
        "ხელშეკრულებით გათვალისწინებული პირობების შესაბამისი",
        "conforming to the contractual terms",
    ),
}
EN_PROPERTIES = {
    **{key: (en,) for key, (_, en) in MODIFIERS.items() if key != "ContractConforming"},
    "MateriallyDefectFree": ("free from material defects",),
    "LegallyDefectFree": ("free from legal defects",),
    "AgreedQuality": ("of the agreed quality",),
}
KA_PROPERTIES = {symbol: forms for forms, symbol in PROPERTIES.items()}
ACTIONS = {
    "deliver": ("მიაწოდოს", "deliver", frozenset({"Goods", "Item"}), True),
    "hand_over": ("გადასცეს", "hand over", frozenset({"Goods", "Item"}), True),
    "return": ("დაუბრუნოს", "return", frozenset({"Money", "Goods", "Item"}), True),
    "request": (
        "მოითხოვოს",
        "request",
        frozenset({"Money", "Compensation", "Refund"}),
        False,
    ),
    "withdraw_consent": ("გამოიხმოს", "withdraw", frozenset({"Consent"}), False),
    "protect": ("დაიცვას", "protect", frozenset({"Datum"}), False),
    "confirm": ("დაადასტუროს", "confirm", frozenset({"OrderReceipt", "Order"}), False),
    "correct": ("გაასწოროს", "correct", frozenset({"Error", "Datum"}), False),
}


@lru_cache(maxsize=1)
def noun_fst():
    return NounFST(
        [
            NounEntry(n.lemma, n.stem, n.alternate, n.inflection_class)
            for n in NOUNS.values()
        ]
    )


@lru_cache(maxsize=256)
def ka_head(concept, case="nominative", number="singular"):
    entry = NOUNS[concept]
    values = noun_fst().generate(entry.lemma, case=case, number=number)
    if len(values) != 1:
        raise Unsupported("No unique reviewed case form")
    return (*entry.prefix, *values[0].split())


def _ka_modifier(symbol, case):
    forms = MODIFIERS[symbol][0].split()
    last = forms[-1]
    if case == "dative" and last.endswith("ი"):
        forms[-1] = last[:-1]
    elif case == "ergative" and last.endswith("ი"):
        forms[-1] = last[:-1] + "მა"
    return tuple(forms)


def ka_np(nominal, case="nominative"):
    return " ".join(
        (
            *[
                word
                for symbol in nominal.modifiers
                for word in _ka_modifier(symbol, case)
            ],
            *ka_head(nominal.concept, case, nominal.number),
        )
    )


def _modifier_parse(forms, language, case="nominative"):
    if not forms:
        return ()
    options = []
    for symbol, pair in MODIFIERS.items():
        phrase = (
            _ka_modifier(symbol, case) if language == "ka" else tuple(pair[1].split())
        )
        if tuple(forms[: len(phrase)]) == phrase:
            try:
                rest = _modifier_parse(forms[len(phrase) :], language, case)
                options.append((symbol, *rest))
            except Unsupported:
                continue
    if len(options) != 1:
        raise Unsupported("Unknown or ambiguous noun modifier")
    return options[0]


def parse_ka_np(forms, case="nominative"):
    forms = tuple(forms)
    candidates = []
    for symbol in NOUNS:
        for number in ("singular", "plural"):
            head = ka_head(symbol, case, number)
            if len(forms) >= len(head) and forms[-len(head) :] == head:
                try:
                    candidates.append(
                        Nominal(
                            symbol,
                            _modifier_parse(forms[: -len(head)], "ka", case),
                            number,
                        )
                    )
                except Unsupported:
                    continue
    if len(candidates) != 1:
        raise (
            Ambiguous("Competing noun interpretations")
            if candidates
            else Unsupported("Unknown noun phrase or unsupported case")
        )
    return candidates[0]


def en_number(nominal):
    return (
        "plural"
        if nominal.concept == "Goods" or nominal.number == "plural"
        else "singular"
    )


def en_np(nominal, *, article=True):
    noun = NOUNS[nominal.concept]
    head = noun.english if nominal.number == "singular" else noun.english_plural
    before = [MODIFIERS[s][1] for s in nominal.modifiers if s != "ContractConforming"]
    after = [MODIFIERS[s][1] for s in nominal.modifiers if s == "ContractConforming"]
    words = [*before, head, *after]
    if article:
        words.insert(0, "the")
    return " ".join(words)


def parse_en_np(forms, *, article=True):
    forms = tuple(forms)
    determiner = None
    if article:
        if not forms or forms[0] not in {"the", "a", "an"}:
            raise Unsupported("Use a supported English article and noun phrase")
        determiner = forms[0]
        forms = forms[1:]
    suffix = tuple(MODIFIERS["ContractConforming"][1].split())
    extra = ()
    if len(forms) > len(suffix) and forms[-len(suffix) :] == suffix:
        forms = forms[: -len(suffix)]
        extra = ("ContractConforming",)
    candidates = []
    for symbol, noun in NOUNS.items():
        for number, word in (
            ("singular", noun.english),
            ("plural", noun.english_plural),
        ):
            if number == "plural" and noun.english_plural == noun.english:
                continue
            head = tuple(word.split())
            if len(forms) >= len(head) and forms[-len(head) :] == head:
                try:
                    modifiers = _modifier_parse(forms[: -len(head)], "en")
                    candidates.append(Nominal(symbol, (*modifiers, *extra), number))
                except Unsupported:
                    continue
    if len(candidates) != 1:
        raise (
            Ambiguous("Competing noun interpretations")
            if candidates
            else Unsupported("Unknown English noun phrase")
        )
    if determiner in {"a", "an"}:
        result = candidates[0]
        if en_number(result) != "singular" or result.concept in {
            "Money",
            "Compensation",
            "Consent",
        }:
            raise Unsupported("The indefinite article requires a singular count noun")
        vowel = bool(forms and forms[0][0] in "aeiou")
        if (determiner == "an") != vowel:
            raise Unsupported("Unsupported indefinite-article agreement")
    return candidates[0]


def check_action(meaning):
    _, _, patients, recipient_allowed = ACTIONS[meaning.action]
    if meaning.patient.concept not in patients or (
        meaning.recipient is not None and not recipient_allowed
    ):
        raise Unsupported(
            "This action sense does not license the supplied object or recipient"
        )
