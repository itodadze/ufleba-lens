"""Case-frame rules for supplied class-1 links and inferred goods objects."""

from dataclasses import replace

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
    series = {
        "present_future"
        if a.features.screeve in {"present", "future"}
        else "aorist_optative"
        for a in finite
    }
    if len(series) != 1:
        return None
    series = series.pop()
    frame = (
        {"subject": "nominative", "object": "dative"}
        if series == "present_future"
        else {"subject": "ergative", "object": "nominative"}
    )
    return series, frame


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


def check_goods_object_cases(context, links):
    """Apply the same case rule with the automatic goods-object explanation."""
    return tuple(
        replace(
            match,
            rule_id="goods_object.aorist_optative",
            message="With this purchase/delivery verb and first/second-person subject, the goods object takes nominative case.",
        )
        for match in check_clause_cases(context, links)
    )
