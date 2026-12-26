"""Bounded cardinal–noun phrases, not a general Georgian dependency parser.

Recognize ordinary integer counts, followed by at most two adjectives and a
common noun. Stop at unknown words, nominal complements and clause boundaries.
Ordinal, fractional, distributive and suffixed counts are outside this rule.
"""

from ufleba_lens.spelling.rules import POSTPOSITIONS
from ufleba_lens.text import normalize, quoted_token_indices

_SMALL = [
    "ერთი",
    "ორი",
    "სამი",
    "ოთხი",
    "ხუთი",
    "ექვსი",
    "შვიდი",
    "რვა",
    "ცხრა",
    "ათი",
    "თერთმეტი",
    "თორმეტი",
    "ცამეტი",
    "თოთხმეტი",
    "თხუთმეტი",
    "თექვსმეტი",
    "ჩვიდმეტი",
    "თვრამეტი",
    "ცხრამეტი",
]
_ROUND = ("ოცი", "ორმოცი", "სამოცი", "ოთხმოცი")
_CARDINALS = {
    *_SMALL,
    *_ROUND,
    *(round_[:-1] + "და" + unit for round_ in _ROUND for unit in _SMALL),
    *[
        "ასი",
        "ორასი",
        "სამასი",
        "ოთხასი",
        "ხუთასი",
        "ექვსასი",
        "შვიდასი",
        "რვაასი",
        "ცხრაასი",
        "ათასი",
        "მილიონი",
        "მილიარდი",
    ],
}
_CASES = {"nominative", "ergative", "dative", "genitive", "instrumental", "adverbial"}
_WEAK = {"source_form_of", "source_spelling_variant"}
_IDENTIFIERS = {"მუხლი", "პუნქტი", "თავი", "ნომერი", "კოდი", "მოდელი"}


def cardinal_cases(word):
    """Supported attributive count forms and their compatible noun cases."""
    # Bare ASCII integers only: no IDs, percentages, ranges or decimal guesses.
    if word.isascii() and word.isdecimal() and not word.startswith("0"):
        return _CASES
    for lemma in _CARDINALS:
        if not lemma.endswith("ი"):
            if word == lemma:
                return _CASES
            continue
        stem = lemma[:-1]
        if word == lemma:
            return {"nominative", "genitive", "instrumental"}
        if word == stem:
            return {"dative", "adverbial"}
        if word == stem + "მა":
            return {"ergative"}
    return set()


def _bare(readings):
    return [
        a
        for a in readings
        if a.evidence not in _WEAK
        and not a.feature("postposition")
        and not a.feature("copula_person")
        and not a.feature("clitic")
        and not any(m.kind == "clitic" for d in a.decompositions for m in d.morphemes)
    ]


def counted_nouns(tokens, readings, adjective_repairs, *, case_overrides=None):
    """Yield (head index, plural readings, conditional spelling notes).

    Repairs are morphology-supported adjective proposals supplied by the spelling
    checker. They license only a conditional phrase, never a rewritten input.
    """
    words = [normalize(t.form) for t in tokens]
    case_overrides = case_overrides or {}
    quoted = quoted_token_indices(tokens)
    for i, word in enumerate(words):
        cases = cardinal_cases(word)
        if (
            i in quoted
            or not cases
            or i
            and words[i - 1] in {"№", "#", "-", "–"}
            or i
            and any(a.lemma in _IDENTIFIERS for a in readings[i - 1])
        ):
            continue
        notes = []
        for j in range(i + 1, min(i + 4, len(tokens))):
            values = _bare(readings[j])
            # Attached endings must never disappear from a proposed noun form.
            if not values or any(a.feature("verb_form") == "finite" for a in values):
                if not readings[j] and j in adjective_repairs and j < i + 3:
                    notes.append((tokens[j].form, adjective_repairs[j]))
                    continue
                break
            nouns = [a for a in values if a.part_of_speech == "noun"]
            if nouns:
                # A singular/unknown-number reading or a different case/lemma
                # makes this too ambiguous for an automatic number correction.
                post_case = (
                    POSTPOSITIONS.get(words[j + 1]) if j + 1 < len(words) else None
                )
                if len({a.lemma for a in nouns}) == 1 and all(
                    a.feature("number") == "plural"
                    and (post_case or case_overrides.get(j) or a.feature("case"))
                    in cases
                    for a in nouns
                ):
                    yield j, nouns, tuple(notes)
                break
            if j == i + 3 or not any(a.part_of_speech == "adjective" for a in values):
                break
