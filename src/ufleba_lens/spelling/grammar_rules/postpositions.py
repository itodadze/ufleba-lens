"""Adposition attachment and case checks driven by lexical position properties."""

from ufleba_lens.spelling.grammar_rules.context import (
    NOMINAL_PARTS_OF_SPEECH,
    Match,
    nominal_cases,
)


def _nominal_host(context, index):
    if not 0 <= index < len(context.tokens) or index in context.quoted:
        return False
    if context.lexicon.pronoun(context.words[index]):
        return True
    values = context.readings[index]
    return any(a.part_of_speech in NOMINAL_PARTS_OF_SPEECH for a in values) and not any(
        a.feature("verb_form") == "finite" for a in values
    )


def _following_host(context, index):
    for host in range(index + 1, min(index + 4, len(context.tokens))):
        if _nominal_host(context, host):
            return host
        values = context.readings[host]
        if (
            host in context.quoted
            or not values
            or not all(a.part_of_speech in {"adjective", "determiner"} for a in values)
        ):
            break
    return None


def _host(context, index, entry):
    candidates = []
    if "after" in entry.positions and _nominal_host(context, index - 1):
        candidates.append(index - 1)
    if "before" in entry.positions:
        following = _following_host(context, index)
        if following is not None:
            candidates.append(following)
    # Unknown adjacent words leave a competing attachment possible.
    for neighbor in (index - 1, index + 1):
        if (
            0 <= neighbor < len(context.tokens)
            and not context.readings[neighbor]
            and context.words[neighbor].isalpha()
        ):
            context.note(
                "unknown_attachment",
                "Adposition attachment",
                "An unknown adjacent word prevents choosing the adposition's host.",
                (index, neighbor),
            )
            return None
    if len(candidates) == 1:
        return candidates[0]
    context.note(
        "ambiguous_attachment" if candidates else "missing_attachment",
        "Adposition attachment",
        "Multiple possible hosts remain."
        if candidates
        else "No unique supported nominal host was found.",
        (index,),
    )
    return None


def check_postpositions(context):
    matches = []
    for i, marker in enumerate(context.words):
        entry = context.lexicon.adposition(marker)
        if entry is None or i in context.quoted:
            continue
        host = _host(context, i, entry)
        if host is None:
            continue
        pronoun = context.lexicon.pronoun(context.words[host])
        if pronoun is not None:
            if context.words[host] != pronoun.adposition_host:
                matches.append(
                    Match(
                        host,
                        "personal_postposition." + pronoun.identifier,
                        "Use the lexical personal-pronoun host required by this adposition construction.",
                        (pronoun.adposition_host,),
                    )
                )
            continue
        heads = [
            a
            for a in context.readings[host]
            if a.part_of_speech in NOMINAL_PARTS_OF_SPEECH
            and not a.feature("postposition")
            and not a.feature("copula_person")
        ]
        possible = nominal_cases(heads)
        if possible and entry.case not in possible:
            forms = context.nominal_forms(heads, {entry.case})
            if forms:
                matches.append(
                    Match(
                        host,
                        "postposition." + marker,
                        f"{marker} requires a {entry.case} nominal host in this attachment.",
                        forms,
                        (("case", entry.case),),
                    )
                )
    return tuple(matches)
