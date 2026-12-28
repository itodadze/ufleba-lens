"""Postposition case and I/II-person pronominal-host rules."""

from ufleba_lens.spelling.grammar_rules.context import (
    NOMINAL_PARTS_OF_SPEECH,
    Match,
    nominal_cases,
)
from ufleba_lens.spelling.rules import PERSONAL_HOSTS, POSTPOSITIONS, SUBJECTS


def check_postpositions(context):
    words, readings, quoted = context.words, context.readings, context.quoted
    matches = []
    for i, marker in enumerate(words):
        if marker not in POSTPOSITIONS or i == 0 or i in quoted or i - 1 in quoted:
            continue
        # Despite can precede its nominal: ... მიუხედავად წვიმისა ... .
        # Do not reinterpret the preceding word as its postpositional host.
        if (
            marker == "მიუხედავად"
            and i + 1 < len(words)
            and any(
                a.part_of_speech
                in NOMINAL_PARTS_OF_SPEECH | {"adjective", "determiner"}
                for a in readings[i + 1]
            )
        ):
            continue
        host = words[i - 1]
        if host in PERSONAL_HOSTS:
            replacement, identifier = PERSONAL_HOSTS[host]
            matches.append(
                Match(
                    i - 1,
                    "personal_postposition." + identifier,
                    "This I/II-person pronominal host omits -ს before the postposition.",
                    (replacement,),
                )
            )
            continue
        # Personal pronouns have their own case/allomorph behavior.
        if host in {*SUBJECTS, "ჩემ"}:
            continue
        heads = [
            a
            for a in readings[i - 1]
            if a.part_of_speech in NOMINAL_PARTS_OF_SPEECH
            and not a.feature("postposition")
            and not a.feature("copula_person")
        ]
        possible = nominal_cases(heads)
        expected = POSTPOSITIONS[marker]
        if possible and expected not in possible:
            forms = context.nominal_forms(heads, {expected})
            if forms:
                matches.append(
                    Match(
                        i - 1,
                        "postposition." + marker,
                        f"{marker} requires a {expected} nominal host.",
                        forms,
                        (("case", expected),),
                    )
                )
    return tuple(matches)
