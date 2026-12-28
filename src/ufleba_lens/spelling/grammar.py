"""Coordinate named grammar rules and merge compatible token corrections."""

from collections import defaultdict
from dataclasses import replace

from ufleba_lens.lexicon.grammar import default_lexicon
from ufleba_lens.spelling.grammar_rules.clause_cases import check_clause_cases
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
from ufleba_lens.spelling.grammar_rules.subject_agreement import (
    check_subject_agreement,
    check_subject_number_agreement,
)
from ufleba_lens.spelling.syntax_links import infer_clause_links, infer_modifier_links

__all__ = ["GrammarChecker", "Match"]


class GrammarChecker:
    def __init__(self, morphology, *, lexicon=None):
        self.morphology = morphology
        self.lexicon = lexicon or default_lexicon()

    def check(
        self,
        tokens,
        readings,
        *,
        adjective_repairs=None,
        supplied_links=(),
        supplied_modifiers=(),
        diagnostics=None,
    ):
        context = RuleContext(
            self.morphology,
            tokens,
            readings,
            lexicon=self.lexicon,
            adjective_repairs=adjective_repairs,
            diagnostics=diagnostics,
        )
        clauses = (*supplied_links, *infer_clause_links(context, supplied_links))
        # Object case informs the following counted-noun correction. Keep rule
        # order stable: the first match supplies a combined proposal's rule ID.
        case_matches = (*check_clause_cases(context, clauses),)
        case_overrides = {
            m.token_index: dict(m.required_features)["case"] for m in case_matches
        }
        nominal_matches = (
            *case_matches,
            *check_counted_noun_number(
                context,
                adjective_repairs=adjective_repairs,
                case_overrides=case_overrides,
            ),
            *check_postpositions(context),
        )
        constraints = defaultdict(list)
        for match in nominal_matches:
            if "case" in dict(match.required_features):
                constraints[match.token_index].append(match)
        return (
            *nominal_matches,
            *check_modifier_cases(
                context,
                (
                    *supplied_modifiers,
                    *infer_modifier_links(context, supplied_modifiers),
                ),
                head_constraints=constraints,
            ),
            *check_subject_agreement(context),
            *check_subject_number_agreement(context, clauses),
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
                    related_rules=tuple(
                        dict.fromkeys(
                            r
                            for m in group
                            for r in (m.rule_id, *m.related_rules)
                            if r != group[0].rule_id
                        )
                    ),
                    conditions=tuple(
                        dict.fromkeys(c for m in group for c in m.conditions)
                    ),
                )
