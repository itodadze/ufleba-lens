"""Coordinate named grammar rules and merge compatible token corrections."""

from collections import defaultdict
from dataclasses import replace

from ufleba_lens.spelling.grammar_rules.clause_cases import (
    check_clause_cases,
    check_goods_object_cases,
)
from ufleba_lens.spelling.grammar_rules.context import (
    NOMINAL_PARTS_OF_SPEECH,
    Match,
    RuleContext,
    is_bare_reading,
)
from ufleba_lens.spelling.grammar_rules.modifiers import check_modifier_cases
from ufleba_lens.spelling.grammar_rules.number_agreement import (
    check_counted_noun_number,
)
from ufleba_lens.spelling.grammar_rules.postpositions import check_postpositions
from ufleba_lens.spelling.grammar_rules.subject_agreement import check_subject_agreement
from ufleba_lens.spelling.object_cases import infer_object_links

__all__ = ["GrammarChecker", "Match"]


class GrammarChecker:
    def __init__(self, morphology):
        self.morphology = morphology

    def automatic(self, tokens, readings, *, adjective_repairs=None, supplied_links=()):
        context = RuleContext(self.morphology, tokens, readings)
        inferred = tuple(
            infer_object_links(
                tokens, readings, context.verb_readings, supplied_links=supplied_links
            )
        )
        # Object case informs the following counted-noun correction. Keep rule
        # order stable: the first match supplies a combined proposal's rule ID.
        return (
            *check_goods_object_cases(context, inferred),
            *check_counted_noun_number(
                context, adjective_repairs=adjective_repairs, object_links=inferred
            ),
            *check_postpositions(context),
            *check_subject_agreement(context),
        )

    def linked(self, tokens, readings, clause_links=(), modifier_links=()):
        context = RuleContext(self.morphology, tokens, readings)
        return (
            *check_clause_cases(context, clause_links),
            *check_modifier_cases(context, modifier_links),
        )

    def combine(self, matches, readings):
        """One proposal per token, satisfying all applicable nominal constraints."""
        groups = defaultdict(list)
        for match in matches:
            groups[match.token_index].append(match)
        for index, group in groups.items():
            if len(group) == 1 or not all(m.required_features for m in group):
                yield from group
                continue
            constraints = {}
            for match in group:
                for key, value in match.required_features:
                    if key in constraints and constraints[key] != value:
                        raise ValueError(
                            f"Conflicting grammar constraints for token {index}: {key}."
                        )
                    constraints[key] = value
            forms = set()
            pos = (
                {"adjective"}
                if any(m.rule_id.startswith("modifier.") for m in group)
                else NOMINAL_PARTS_OF_SPEECH
            )
            for a in readings[index]:
                if a.part_of_speech not in pos or not is_bare_reading(a):
                    continue
                features = {k: a.feature(k) for k in ("case", "number")}
                features.update(constraints)
                if all(v is not None for v in features.values()):
                    forms.update(
                        self.morphology.generate(a.lemma, a.part_of_speech, **features)
                    )
            if forms:
                yield replace(
                    group[0],
                    replacements=tuple(sorted(forms)),
                    message=" ".join(dict.fromkeys(m.message for m in group)),
                    required_features=tuple(sorted(constraints.items())),
                    related_rules=tuple(dict.fromkeys(m.rule_id for m in group[1:])),
                )
