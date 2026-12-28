"""Attributive modifier case agreement over inferred or supplied head links."""

from ufleba_lens.spelling.grammar_rules.context import (
    NOMINAL_PARTS_OF_SPEECH,
    Match,
    RequiredEdit,
    nominal_cases,
    validate_token_index,
)
from ufleba_lens.spelling.rules import CASES


def check_modifier_cases(context, modifier_links, *, head_constraints=None):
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
        constraints = (head_constraints or {}).get(link.head, ())
        constrained = {dict(match.required_features)["case"] for match in constraints}
        if constrained:
            expected = constrained
        if (
            not expected
            or not actual
            or expected & actual
            or not expected <= set(CASES)
            or len(expected) != 1
        ):
            if not expected or not actual or len(expected) > 1:
                context.note(
                    "ambiguous_modifier_case",
                    "Modifier agreement",
                    "Case information does not establish one modifier–head agreement target.",
                    (link.modifier, link.head),
                )
            continue
        forms = context.nominal_forms(modifiers, expected, modifier=True)
        if forms:
            for case in sorted(expected):
                matches.append(
                    Match(
                        link.modifier,
                        "modifier." + case,
                        f"The supported modifier–head link requires {case}; modifier number is not copied from the head."
                        + (
                            " Apply together with the proposed head correction."
                            if constraints
                            else ""
                        ),
                        forms,
                        (
                            ("case", case),
                            ("number", "singular"),
                            ("usage", "attributive"),
                        ),
                        tuple(match.rule_id for match in constraints),
                        (
                            RequiredEdit(
                                link.head,
                                "The adjective correction assumes this noun case correction.",
                                (("case", case),),
                            ),
                        )
                        if constraints
                        else (),
                    )
                )
    return tuple(matches)
