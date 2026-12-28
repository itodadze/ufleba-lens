"""Case-frame rules for supplied or uniquely inferred class-1 argument links."""

from ufleba_lens.spelling.frames import class1_frame
from ufleba_lens.spelling.grammar_rules.context import (
    NOMINAL_PARTS_OF_SPEECH,
    Match,
    nominal_cases,
    validate_token_index,
)
from ufleba_lens.text import normalize


def _case_frame(context, link):
    """Validate the link and resolve one supported, non-inverted case frame."""
    tokens = context.tokens
    validate_token_index(link.predicate, tokens)
    if link.verb_class != "class_1_transitive":
        raise ValueError(
            "Only an explicitly declared class-1 transitive frame is supported"
        )
    indices = [
        link.predicate,
        *(i for i in (link.subject, link.direct_object) if i is not None),
    ]
    for index in indices:
        validate_token_index(index, tokens)
    if len(set(indices)) != len(indices):
        raise ValueError("A syntax link cannot reuse one token for distinct core roles")
    finite = context.verb_readings(normalize(tokens[link.predicate].form))
    if not finite or any(
        a.features.inverted
        or a.features.screeve not in {"present", "future", "aorist", "optative"}
        for a in finite
    ):
        return None
    frames = {class1_frame(a.features.screeve) for a in finite}
    if len(frames) != 1:
        return None
    frame = frames.pop()
    return frame.series, {"subject": frame.subject, "object": frame.object}


def check_clause_cases(context, links):
    readings = context.readings
    matches = []
    for link in links:
        resolved = _case_frame(context, link)
        if resolved is None:
            continue
        series, frame = resolved
        for role, index in (
            ("subject", link.subject),
            ("object", link.direct_object),
        ):
            if index is None:
                continue
            heads = [
                a
                for a in readings[index]
                if a.part_of_speech in NOMINAL_PARTS_OF_SPEECH
                and not a.feature("postposition")
                and not a.feature("copula_person")
            ]
            cases = nominal_cases(heads)
            if cases and frame[role] not in cases:
                forms = context.nominal_forms(heads, {frame[role]})
                if forms:
                    matches.append(
                        Match(
                            index,
                            f"class1.{role}.{series}",
                            f"The supported class-1 {role} link requires {frame[role]} in {series}.",
                            forms,
                            (("case", frame[role]),),
                        )
                    )
    return tuple(matches)
