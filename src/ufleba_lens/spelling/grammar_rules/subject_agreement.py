"""Explicit-pronoun subject agreement, with conservative clause/role guards."""

from ufleba_lens.spelling.grammar_rules.context import NOMINAL_PARTS_OF_SPEECH, Match
from ufleba_lens.spelling.numerals import cardinal_cases
from ufleba_lens.spelling.rules import (
    CLAUSE_BOUNDARIES,
    POSTPOSITIONS,
    SUBJECT_IDS,
    SUBJECTS,
)


def _subject_verb_pair(context, scope, end):
    """Return one unambiguous explicit subject and finite verb, or abstain."""
    words, readings = context.words, context.readings
    pronouns = [
        i
        for i in scope
        if words[i] in SUBJECTS and not (i + 1 < end and words[i + 1] in POSTPOSITIONS)
    ]
    verbs = [
        (i, context.verb_readings(words[i]))
        for i in scope
        if any(a.feature("verb_form") == "finite" for a in readings[i])
        and words[i] != "უნდა"
    ]
    verbs = [(i, values) for i, values in verbs if values]
    competing = [
        i
        for i in scope
        if i not in pronouns
        and any(
            a.part_of_speech == "pronoun"
            or (
                a.part_of_speech in NOMINAL_PARTS_OF_SPEECH
                and a.lemma
                in {
                    "მომხმარებელი",
                    "მოვაჭრე",
                    "მყიდველი",
                    "გამყიდველი",
                    "კურიერი",
                    "ოპერატორი",
                }
            )
            for a in readings[i]
        )
    ]
    if len(pronouns) != 1 or len(verbs) != 1 or competing:
        return None
    return pronouns[0], *verbs[0]


def _agreement_match(context, pronoun_index, verb_index, finite):
    """Keep subject agreement separate from object/recipient agreement."""
    words, tokens = context.words, context.tokens
    person, number = SUBJECTS[words[pronoun_index]]
    if any(a.features.person is None or a.features.number is None for a in finite):
        return None
    if any((a.features.person, a.features.number) == (person, number) for a in finite):
        return None
    if any(
        a.features.object_person == person
        and a.features.object_number in {None, number}
        for a in finite
    ):
        return None
    forms = context.verb_forms(finite, person, number)
    if not forms:
        return None
    return Match(
        verb_index,
        "subject." + SUBJECT_IDS[words[pronoun_index]],
        f"With explicit {tokens[pronoun_index].form}, the verb needs subject person {person}, {number}. Object agreement is kept separate.",
        forms,
    )


def check_subject_agreement(context):
    matches = []
    words, tokens, quoted = context.words, context.tokens, context.quoted
    # Hard boundaries and coordination block cross-clause agreement.
    begin = 0
    for end in range(len(tokens) + 1):
        if end != len(tokens) and words[end] not in CLAUSE_BOUNDARIES:
            continue
        scope = range(begin, end)
        begin = end + 1
        if any(index in quoted for index in scope):
            continue
        pair = _subject_verb_pair(context, scope, end)
        if pair is None:
            continue
        match = _agreement_match(context, *pair)
        if match is not None:
            matches.append(match)
    return tuple(matches)


def check_domain_subject_agreement(context, links):
    """Only animate domain subjects with an inferred class-1 role qualify."""
    matches = []
    if any(cardinal_cases(word) for word in context.words):
        return ()  # Counted animate subjects need their own agreement treatment.
    for link in links:
        heads = [
            a for a in context.readings[link.subject] if a.part_of_speech == "noun"
        ]
        numbers = {a.feature("number") for a in heads}
        if len(numbers) != 1 or None in numbers:
            continue
        number = next(iter(numbers))
        finite = context.verb_readings(context.words[link.predicate])
        if any(a.features.number is None for a in finite) or any(
            a.features.number == number for a in finite
        ):
            continue
        forms = context.verb_forms(finite, 3, number)
        if forms:
            matches.append(
                Match(
                    link.predicate,
                    "subject.third_person_domain",
                    f"The unambiguous animate subject {context.tokens[link.subject].form} requires third-person {number} agreement.",
                    forms,
                )
            )
    return tuple(matches)
