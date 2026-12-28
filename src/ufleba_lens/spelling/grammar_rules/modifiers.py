"""Attributive modifier case agreement over explicitly supplied head links."""

from ufleba_lens.spelling.grammar_rules.context import (
    NOMINAL_PARTS_OF_SPEECH,
    Match,
    nominal_cases,
    validate_token_index,
)
from ufleba_lens.spelling.rules import CASES


def check_modifier_cases(context, modifier_links):
    tokens, readings = context.tokens, context.readings
    matches = []
    for link in modifier_links:
        validate_token_index(link.modifier, tokens)
        validate_token_index(link.head, tokens)
        if link.modifier == link.head:
            raise ValueError("A modifier cannot be its own head")
        heads = [
            a
            for a in readings[link.head]
            if a.part_of_speech in NOMINAL_PARTS_OF_SPEECH
        ]
        modifiers = [
            a for a in readings[link.modifier] if a.part_of_speech == "adjective"
        ]
        # A declared attributive link licenses the complete FST attributive
        # paradigm; an untagged dictionary citation is not an extra case.
        attributive = [a for a in modifiers if a.feature("usage") == "attributive"]
        if attributive:
            modifiers = attributive
        expected, actual = nominal_cases(heads), nominal_cases(modifiers)
        if (
            not expected
            or not actual
            or expected & actual
            or not expected <= set(CASES)
            or len(expected) != 1
        ):
            continue
        forms = context.nominal_forms(modifiers, expected, modifier=True)
        if forms:
            for case in sorted(expected):
                matches.append(
                    Match(
                        link.modifier,
                        "modifier." + case,
                        f"The supplied modifier–head link requires {case}; modifier number is not copied from the head.",
                        forms,
                        (
                            ("case", case),
                            ("number", "singular"),
                            ("usage", "attributive"),
                        ),
                    )
                )
    return tuple(matches)
