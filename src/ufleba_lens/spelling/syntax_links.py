"""Infer local syntax from case/agreement constraints, independent of noun lemmas.

A correction needs one uniquely licensed assignment with at most one case
mismatch. Explicit pronouns or another case-marked argument provide anchors.
Missing lexical frames, competing attachments/roles and coordination abstain.
"""

from itertools import permutations

from ufleba_lens.spelling.frames import resolve_frame
from ufleba_lens.spelling.grammar_rules.context import is_bare_reading, nominal_cases
from ufleba_lens.spelling.models import ClauseLink, ModifierLink


def clause_scopes(context):
    begin = 0
    for end in range(len(context.tokens) + 1):
        if (
            end < len(context.tokens)
            and context.words[end] not in context.lexicon.clause_boundaries
        ):
            continue
        scope = range(begin, end)
        begin = end + 1
        if scope and not any(i in context.quoted for i in scope):
            yield scope


def coordination_blocks(context, scope):
    """Only treat conjunctions as clause boundaries when both sides have verbs."""
    for boundary, direction in ((scope.start - 1, -1), (scope.stop, 1)):
        if (
            not 0 <= boundary < len(context.tokens)
            or context.words[boundary] not in context.lexicon.coordinators
        ):
            continue
        if direction < 0:
            begin = boundary - 1
            while (
                begin >= 0
                and context.words[begin] not in context.lexicon.clause_boundaries
            ):
                begin -= 1
            other = range(begin + 1, boundary)
        else:
            end = boundary + 1
            while (
                end < len(context.tokens)
                and context.words[end] not in context.lexicon.clause_boundaries
            ):
                end += 1
            other = range(boundary + 1, end)
        if (
            any(i in context.quoted for i in other)
            or not context.predicates(other)
            or not context.predicates(scope)
        ):
            return True
    return False


def _noun_heads(context, scope):
    heads = {}
    for i in scope:
        values = context.readings[i]
        nouns = [a for a in values if a.part_of_speech in {"noun", "proper_noun"}]
        if not nouns:
            continue
        # A noun/adjective alternative can also change the phrase structure.
        if len(nouns) != len(values) or not all(is_bare_reading(a) for a in nouns):
            context.note(
                "ambiguous_nominal",
                "Clause roles",
                "This token may be a modifier or has attached grammatical components; a bare noun role is not established.",
                (i,),
            )
            return None
        cases = nominal_cases(nouns)
        if not cases or not cases <= {"nominative", "ergative", "dative"}:
            context.note(
                "unresolved_nominal_case",
                "Clause roles",
                "The nominal case is unknown or outside the core argument cases supported here.",
                (i,),
            )
            return None
        if i + 1 < scope.stop and context.lexicon.adposition(context.words[i + 1]):
            context.note(
                "postpositional_phrase",
                "Clause roles",
                "A nominal governed by an adposition is not treated as a bare subject or direct object.",
                (i, i + 1),
            )
            return None
        heads[i] = cases
    return heads


def explicit_subject(context, scope, verbs):
    """A matching I/II pronoun is an anchor only without competing object agreement."""
    candidates = [(i, context.lexicon.pronoun(context.words[i])) for i in scope]
    candidates = [(i, p) for i, p in candidates if p and context.words[i] == p.form]
    if len(candidates) != 1:
        return None
    i, pronoun = candidates[0]
    if not verbs or any(
        (v.features.person, v.features.number) != (pronoun.person, pronoun.number)
        or v.features.inverted
        or (
            v.features.object_person == pronoun.person
            and v.features.object_number in {None, pronoun.number}
        )
        for v in verbs
    ):
        return None
    return i


def _nominal_roles(reading, frame):
    """Keep each reading's correlated person/role information together."""
    f = reading.features
    if f.person is None or (
        f.object_person in {1, 2} and f.object_role == "unspecified"
    ):
        return None
    roles = {}
    if f.person == 3:
        roles["subject"] = frame.subject
    if f.object_person in {None, 3} or f.object_role == "indirect_object":
        roles["object"] = frame.object
    if frame.indirect_object and (
        f.object_person in {None, 3} or f.object_role in {"object", "direct_object"}
    ):
        roles["indirect_object"] = "dative"
    return roles


def _unique_assignment(verbs, frame, heads, *, expressed_subject, report=None):
    candidates = set()
    for reading in verbs:
        roles = _nominal_roles(reading, frame)
        if roles is None:
            if report:
                report(
                    "unknown_agreement",
                    "Some verb readings lack the person/role information required for a unique assignment.",
                )
            return None
        if expressed_subject:
            roles.pop("subject", None)
        for assignment in permutations(roles, len(heads)):
            cost = sum(
                roles[role] not in cases
                for role, cases in zip(assignment, heads.values(), strict=True)
            )
            if cost <= 1:
                mapping = tuple(sorted(zip(assignment, heads, strict=True)))
                candidates.add((cost, mapping))
    if not candidates:
        if report:
            report(
                "unsupported_roles",
                "No role assignment fits the supported one-case-repair model.",
            )
        return None
    minimum = min(cost for cost, _ in candidates)
    best = [dict(mapping) for cost, mapping in candidates if cost == minimum]
    if len(best) == 1:
        return best[0]
    if report:
        report(
            "ambiguous_roles",
            "Multiple equally plausible grammatical role assignments remain; no correction is chosen.",
        )
    return None


def infer_clause_links(context, supplied_links=()):
    supplied = {link.predicate for link in supplied_links}
    for scope in clause_scopes(context):
        # A conjunction may coordinate noun phrases rather than clauses.
        if coordination_blocks(context, scope):
            context.note(
                "coordination",
                "Clause roles",
                "The conjunction may join participants rather than independent clauses; role inference abstains.",
                scope,
            )
            continue
        if any(not context.readings[i] and context.words[i].isalpha() for i in scope):
            context.note(
                "unknown_word",
                "Clause roles",
                "An unanalysed word prevents a complete role analysis.",
                scope,
            )
            continue
        predicates = context.predicates(scope)
        if len(predicates) != 1:
            if len(predicates) > 1:
                context.note(
                    "multiple_predicates",
                    "Clause roles",
                    "This segment contains multiple finite predicates; a single-clause frame is insufficient.",
                    scope,
                )
            continue
        predicate, verbs = predicates[0]
        if predicate in supplied:
            continue
        frame = resolve_frame(
            verbs,
            context.lexicon,
            report=lambda code, message, predicate=predicate: context.note(
                code, "Clause roles", message, (predicate,)
            ),
        )
        if frame is None:
            continue
        heads = _noun_heads(context, scope)
        if heads is None or not heads or len(heads) > 2:
            if heads and len(heads) > 2:
                context.note(
                    "extra_arguments",
                    "Clause roles",
                    "More nominal heads occur than this bounded role checker can assign.",
                    scope,
                )
            continue
        if any(
            context.lexicon.adposition(context.words[i])
            or (
                any(a.part_of_speech == "pronoun" for a in context.readings[i])
                and not context.lexicon.pronoun(context.words[i])
                and context.words[i] not in context.lexicon.possessives
            )
            for i in scope
        ):
            context.note(
                "unresolved_argument",
                "Clause roles",
                "A pronoun or adposition phrase needs attachment information before core roles can be assigned.",
                scope,
            )
            continue
        subject = explicit_subject(context, scope, verbs)
        pronouns = [
            i
            for i in scope
            if context.lexicon.pronoun(context.words[i])
            and context.words[i] not in context.lexicon.possessives
        ]
        if pronouns and (subject is None or pronouns != [subject]):
            context.note(
                "unresolved_subject",
                "Clause roles",
                "Explicit pronouns do not establish one compatible subject reading; case checks are deferred.",
                scope,
            )
            continue
        if subject is not None:
            mapping = _unique_assignment(
                verbs,
                frame,
                heads,
                expressed_subject=True,
                report=lambda code, message, scope=scope: context.note(
                    code, "Clause roles", message, scope
                ),
            )
            if mapping and "object" in mapping:
                yield ClauseLink(predicate, direct_object=mapping["object"])
            continue
        # A lone noun and an omitted subject do not justify choosing which word
        # is wrong: a verb-person repair may compete with a noun-case repair.
        if len(heads) != 2:
            context.note(
                "unanchored_argument",
                "Clause roles",
                "A lone noun with an omitted subject does not establish whether a noun-case or verb-agreement repair is intended.",
                scope,
            )
            continue
        mapping = _unique_assignment(
            verbs,
            frame,
            heads,
            expressed_subject=False,
            report=lambda code, message, scope=scope: context.note(
                code, "Clause roles", message, scope
            ),
        )
        if mapping is None or set(mapping) != {"subject", "object"}:
            continue
        yield ClauseLink(predicate, mapping["subject"], mapping["object"])


def infer_modifier_links(context, supplied_links=()):
    supplied = {link.modifier for link in supplied_links}
    for head, readings in enumerate(context.readings):
        if (
            head in context.quoted
            or not readings
            or not all(
                a.part_of_speech in {"noun", "proper_noun"} and is_bare_reading(a)
                for a in readings
            )
        ):
            continue
        if head + 1 < len(context.tokens) and context.lexicon.adposition(
            context.words[head + 1]
        ):
            continue
        for modifier in range(head - 1, max(-1, head - 3), -1):
            values = context.readings[modifier]
            if (
                modifier in context.quoted
                or not values
                or not all(
                    a.part_of_speech == "adjective" and is_bare_reading(a)
                    for a in values
                )
            ):
                break
            if modifier not in supplied:
                yield ModifierLink(modifier, head)
