"""Singular counted nouns, preserving case and conditional adjective repairs."""

from ufleba_lens.spelling.grammar_rules.context import Match, RequiredEdit
from ufleba_lens.spelling.numerals import counted_nouns


def check_counted_noun_number(context, *, adjective_repairs=None, case_overrides=None):
    tokens, readings = context.tokens, context.readings
    matches = []
    for index, heads, notes in counted_nouns(
        tokens,
        readings,
        adjective_repairs or {},
        case_overrides=case_overrides,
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
                    conditions=tuple(
                        RequiredEdit(
                            j,
                            "The counted-noun phrase assumes this adjective spelling repair.",
                            replacement=repair,
                        )
                        for j, repair in (adjective_repairs or {}).items()
                        if max(0, index - 3) <= j < index
                        and (tokens[j].form, repair) in notes
                    ),
                )
            )
    return tuple(matches)
