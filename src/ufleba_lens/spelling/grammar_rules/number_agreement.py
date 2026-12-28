"""Singular counted nouns, preserving case and conditional adjective repairs."""

from ufleba_lens.spelling.grammar_rules.context import Match
from ufleba_lens.spelling.numerals import counted_nouns


def check_counted_noun_number(
    context, *, adjective_repairs=None, object_links=(), case_overrides=None
):
    tokens, readings = context.tokens, context.readings
    matches = []
    for index, heads, notes in counted_nouns(
        tokens,
        readings,
        adjective_repairs or {},
        case_overrides={
            **{link.direct_object: "nominative" for link in object_links},
            **(case_overrides or {}),
        },
    ):
        forms = set()
        for head in heads:
            forms.update(
                context.morphology.generate(
                    head.lemma, "noun", case=head.feature("case"), number="singular"
                )
            )
        if forms:
            message = "After a cardinal numeral, use a singular counted noun."
            if notes:
                message += (
                    " Assuming the adjective correction: "
                    + "; ".join(
                        f"{original} → {replacement}" for original, replacement in notes
                    )
                    + "."
                )
            matches.append(
                Match(
                    index,
                    "numeral.noun_number",
                    message,
                    tuple(sorted(forms)),
                    (("number", "singular"),),
                )
            )
    return tuple(matches)
