"""Simple permissions and obligations with a controlled optative action.

Deliberately limited to one clause, third-person nominal participants and explicit
arguments. Negating the modal itself is left unresolved: absence of an obligation
is different from a prohibition. No permission/obligation implies performance.
"""

from ufleba_lens.semantics.builder import (
    Builder,
    RuleMismatch,
    between,
    lemma,
    nominal,
    one,
)
from ufleba_lens.semantics.permission import _permission
from ufleba_lens.text import normalize

_PERMITTED = {"მოთხოვნა": "request", "გამოხმობა": "withdraw_consent"}
_REQUIRED = {
    "მიწოდება": ("deliver", True),
    "დაცვა": ("protect", False),
}
_BOUNDARIES = {"თუ", "რომ", "რადგან", "მაგრამ", "ვიდრე", "როცა", "და", "ან"}
_ACTORS = {
    "მოვაჭრე",
    "მომხმარებელი",
    "გამყიდველი",
    "მყიდველი",
    "კურიერი",
    "პირი",
    "მხარე",
}


def _single_clause(words):
    if any(normalize(w.form) in _BOUNDARIES for w in words) or any(
        w.pos == "punctuation" and (w.form != "." or w.id != len(words)) for w in words
    ):
        raise RuleMismatch(
            "Simple modal rules exclude questions, coordination and subordinate clauses"
        )


def _action(words, meanings):
    action = one(
        words,
        lambda w: w.pos == "verb" and w.finite and w.lemma in meanings,
        "supported modal action",
    )
    if action.screeve != "optative" or action.person != 3:
        raise RuleMismatch(
            "A simple modal action needs an evidenced third-person optative reading"
        )
    return action


def _modifiers(builder, heads):
    """Attach only contiguous prenominal adjectives/genitives to each argument."""
    head_ids = {w.id for w in heads}
    for head in heads:
        modifiers = []
        for word in reversed(builder.words[: head.id - 1]):
            if word.id in head_ids or not (
                word.pos == "adjective"
                or (word.pos == "noun" and word.case == "genitive")
            ):
                break
            modifiers.append(word)
        builder.modifiers((*reversed(modifiers), head), head)


def simple_permission(text, words):
    _single_clause(words)
    have = lemma(words, "ქონა")
    before, after = between(words, right=have.id), between(words, have.id)
    holder = nominal(before, "dative")
    right = lemma(before, "უფლება")
    if (
        right.pos != "noun"
        or right.case != "nominative"
        or not have.finite
        or have.screeve != "present"
        or have.person != 3
    ):
        raise RuleMismatch("Permission needs a present-tense უფლება აქვს frame")
    action = _action(after, _PERMITTED)
    patient = nominal(after, "nominative")
    if action.lemma == "გამოხმობა" and patient.lemma != "თანხმობა":
        raise RuleMismatch(
            "Only withdrawal of consent has a reviewed sense in this frame"
        )
    # არ adjacent to the modal could deny permission, not negate its action.
    negation = [w for w in words if normalize(w.form) == "არ"]
    if any(w.id <= have.id for w in negation):
        raise RuleMismatch(
            "Negation of permission is outside the simple action-scope rule"
        )
    b = Builder(text, words, "simple_permission", have)
    predicate = b.predicate(
        action,
        _PERMITTED[action.lemma],
        polarity=b.negation(after, action),
        scope="permitted",
    )
    _permission(b, holder, right, have, action, predicate)
    b.argument(predicate, patient, "patient")
    b.dep(action, patient, "obj")
    _modifiers(b, (holder, patient))
    return b.finish()


def simple_obligation(text, words):
    _single_clause(words)
    root = lemma(words, "ვალდებული")
    # Intact noun phrases can move; semantic type and case license core roles.
    actor_candidates = tuple(
        w
        for w in words
        if (
            w.pos == "noun"
            and w.case == "nominative"
            and w.lemma in _ACTORS
            and not w.bound_postposition
        )
    )
    # Preserve the original frame for an unknown holder type: one nominative
    # phrase before the modal. Reordering is licensed only by recognized roles.
    actor = (
        one(actor_candidates, lambda w: True, "supported obligation holder")
        if actor_candidates
        else nominal(between(words, right=root.id), "nominative")
    )
    action = _action(words, _REQUIRED)
    patient = nominal(tuple(w for w in words if w.id != actor.id), "nominative")
    copulas = [w for w in words if w.lemma == "ყოფნა"]
    if "ყოფნა" not in root.lemmas and not copulas:
        raise RuleMismatch("Obligation needs an explicit copula")
    if not any(
        w.finite and w.screeve == "present" and w.person == 3 for w in (root, *copulas)
    ):
        raise RuleMismatch("Only a present-tense obligation is supported")
    if any(normalize(w.form) in {"არ", "ვერ", "ნუ"} for w in words):
        raise RuleMismatch("Negated obligations require separate modal-scope handling")
    sense, needs_recipient = _REQUIRED[action.lemma]
    recipient = nominal(words, "dative") if needs_recipient else None
    b = Builder(text, words, "simple_obligation", root)
    predicate = b.predicate(action, sense, scope="required")
    actor_entity = b.argument(predicate, actor, "agent")
    b.argument(predicate, patient, "patient")
    obligation = b.node(root, "operator", "obligation")
    b.edge(obligation, predicate, "scope")
    b.edge(obligation, actor_entity, "holder")
    b.dep(root, actor, "nsubj")
    b.dep(root, action, "xcomp")
    b.dep(action, patient, "obj")
    if recipient:
        b.argument(predicate, recipient, "recipient")
        b.dep(action, recipient, "iobj")
    for copula in copulas:
        b.dep(root, copula, "cop")
    _modifiers(b, (actor, patient, *((recipient,) if recipient else ())))
    b.decision(
        [root, action],
        "controlled_obligation",
        "The nominative obligation holder controls the optative action; the graph records a requirement, not its completion.",
    )
    return b.finish()
