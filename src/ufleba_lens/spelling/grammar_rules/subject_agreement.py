"""Explicit-pronoun agreement and evidence-dependent animate-plural agreement."""

from dataclasses import replace

from ufleba_lens.spelling.frames import resolve_frame
from ufleba_lens.spelling.grammar_rules.context import (
    Match,
    RequiredEdit,
    nominal_cases,
)
from ufleba_lens.spelling.numerals import cardinal_cases
from ufleba_lens.spelling.syntax_links import clause_scopes, coordination_blocks


def _subject_verb_pair(context, scope, end):
    pronouns = [
        i
        for i in scope
        if (entry := context.lexicon.pronoun(context.words[i])) is not None
        and context.words[i] == entry.form
        and not (i + 1 < end and context.lexicon.adposition(context.words[i + 1]))
    ]
    predicates = context.predicates(scope)
    if len(pronouns) != 1 or len(predicates) != 1:
        return None
    predicate, verbs = predicates[0]
    if not verbs or any(v.features.inverted for v in verbs):
        context.note(
            "inverted_agreement",
            "Subject agreement",
            "The available readings do not establish ordinary non-inverted subject agreement.",
            (predicate,),
        )
        return None
    frame = resolve_frame(
        verbs,
        context.lexicon,
        require_valency=False,
        report=lambda code, message: context.note(
            code, "Subject agreement", message, (predicate,)
        ),
    )
    if frame is None and any(v.features.inverted is not False for v in verbs):
        return None  # An unclassified form may use inverted agreement.
    for i in scope:
        if i in pronouns or i == predicate:
            continue
        values = context.readings[i]
        if (
            not values
            and context.words[i].isalpha()
            and i not in context.adjective_repairs
        ):
            context.note(
                "competing_subject",
                "Subject agreement",
                "Another nominal could be the subject; agreement is not corrected by choosing a noun identity.",
                (i, pronouns[0]),
            )
            return None
        if (
            any(a.part_of_speech == "pronoun" for a in values)
            and context.words[i] not in context.lexicon.possessives
        ):
            return None
        nouns = [a for a in values if a.part_of_speech in {"noun", "proper_noun"}]
        # Any noun can be a competing participant. Its spelling/category never
        # decides the role; a supported frame must exclude the subject reading.
        if nouns and (
            frame is None
            or not nominal_cases(nouns)
            or frame.subject in nominal_cases(nouns)
        ):
            return None
    return pronouns[0], predicate, verbs


def _agreement_match(context, pronoun_index, verb_index, finite):
    pronoun = context.lexicon.pronoun(context.words[pronoun_index])
    person, number = pronoun.person, pronoun.number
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
        "subject." + pronoun.identifier,
        f"With explicit {context.tokens[pronoun_index].form}, the verb needs subject person {person}, {number}. Object agreement is kept separate.",
        forms,
    )


def check_subject_agreement(context):
    matches = []
    for scope in clause_scopes(context):
        if coordination_blocks(context, scope):
            if any(context.lexicon.pronoun(context.words[i]) for i in scope):
                context.note(
                    "coordination",
                    "Subject agreement",
                    "Coordinated participants require a combined agreement analysis; this single-subject check abstains.",
                    scope,
                )
            continue
        pair = _subject_verb_pair(context, scope, scope.stop)
        if pair is not None and (match := _agreement_match(context, *pair)) is not None:
            repairs = [
                f"{context.tokens[i].form} → {context.adjective_repairs[i]}"
                for i in scope
                if i in context.adjective_repairs
            ]
            if repairs:
                match = replace(
                    match,
                    message=match.message
                    + " Assuming adjective correction: "
                    + "; ".join(repairs)
                    + ".",
                    conditions=tuple(
                        RequiredEdit(
                            i,
                            "The agreement check assumes this unknown word is repaired as an adjective.",
                            replacement=context.adjective_repairs[i],
                        )
                        for i in scope
                        if i in context.adjective_repairs
                    ),
                )
            matches.append(match)
    return tuple(matches)


def _counted_subject(context, head):
    for index in range(head - 1, max(-1, head - 4), -1):
        if cardinal_cases(context.words[index]):
            context.note(
                "counted_subject",
                "Subject number",
                "A counted subject requires a dedicated agreement analysis.",
                (index, head),
            )
            return True
        values = context.readings[index]
        if not values or not all(a.part_of_speech == "adjective" for a in values):
            break
    return False


def check_subject_number_agreement(context, links):
    """Animacy must be supplied by morphology, never guessed from noun identity.

    Current default noun resources lack animacy, so this conditional check does
    not activate there. Singular honorific/plural agreement is not corrected.
    """
    matches = []
    for link in links:
        if link.subject is None:
            continue
        if _counted_subject(context, link.subject):
            continue
        heads = [
            a
            for a in context.readings[link.subject]
            if a.part_of_speech in {"noun", "proper_noun"}
        ]
        if not heads or any(a.feature("number") != "plural" for a in heads):
            continue
        finite = context.verb_readings(context.words[link.predicate])
        if not finite or any(
            a.features.person != 3
            or a.features.inverted
            or a.features.number in {None, "plural"}
            for a in finite
        ):
            continue
        if any(a.feature("animacy") is None for a in heads):
            context.note(
                "missing_animacy",
                "Subject number",
                "Plural-noun agreement needs explicit animacy evidence; the default lexicon does not supply it.",
                (link.subject, link.predicate),
            )
            continue
        if any(a.feature("animacy") != "animate" for a in heads):
            continue
        forms = context.verb_forms(finite, 3, "plural")
        if forms:
            matches.append(
                Match(
                    link.predicate,
                    "subject.animate_plural",
                    "The uniquely linked plural subject has explicit animate morphology and requires plural agreement.",
                    forms,
                )
            )
    return tuple(matches)
