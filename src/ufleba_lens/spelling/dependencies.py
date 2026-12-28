"""Resolve grammatical preconditions against the final, ranked edit proposals."""

from collections import defaultdict
from dataclasses import replace

from ufleba_lens.spelling.grammar_rules.context import NOMINAL_PARTS_OF_SPEECH
from ufleba_lens.spelling.models import Diagnostic, EditDependency
from ufleba_lens.text import normalize


def _compatible(form, conditions, lookup):
    for condition in conditions:
        if condition.replacement is not None and normalize(form) != normalize(
            condition.replacement
        ):
            return False
        if condition.features and not any(
            a.part_of_speech in NOMINAL_PARTS_OF_SPEECH
            and all(a.feature(k) == v for k, v in condition.features)
            for a in lookup(form)
        ):
            return False
    return True


def resolve_dependencies(issues, conditions, tokens, lookup, diagnostics):
    """Keep a conditional edit only when its prerequisites are available.

    Final suggestions matter: noun case/number constraints may have been merged
    after an adjective rule ran. Remove downstream edits if a prerequisite drops.
    """
    available = defaultdict(set)
    for issue in issues:
        available[issue.start, issue.end].update(
            s.replacement for s in issue.suggestions
        )
    result = []
    for issue in issues:
        grouped = defaultdict(list)
        for condition in conditions.get((issue.start, issue.end, issue.rule_id), ()):
            grouped[condition.token_index].append(condition)
        dependencies = []
        for index, requirements in grouped.items():
            token = tokens[index]
            allowed = tuple(
                sorted(
                    f
                    for f in available[token.start, token.end]
                    if _compatible(f, requirements, lookup)
                )
            )
            dependencies.append(
                EditDependency(
                    token.start,
                    token.end,
                    token.form,
                    allowed,
                    " ".join(dict.fromkeys(c.reason for c in requirements)),
                )
            )
        result.append(replace(issue, dependencies=tuple(dependencies)))
    while True:
        available = defaultdict(set)
        for issue in result:
            available[issue.start, issue.end].update(
                s.replacement for s in issue.suggestions
            )
        kept = []
        for issue in result:
            if any(
                not (set(d.replacements) & available[d.start, d.end])
                for d in issue.dependencies
            ):
                diagnostics.append(
                    Diagnostic(
                        "dependency_unavailable",
                        "Correction dependencies",
                        "A conditional suggestion was withheld because its required correction is unavailable.",
                        issue.start,
                        issue.end,
                    )
                )
            else:
                kept.append(issue)
        if len(kept) == len(result):
            return tuple(kept)
        result = kept
