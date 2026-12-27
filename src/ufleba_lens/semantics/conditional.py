"""Conditional acknowledgment and a delivery obligation with a scoped deadline."""

from ufleba_lens.semantics.builder import (
    Builder,
    RuleMismatch,
    between,
    lemma,
    nominal,
    one,
)


def conditional_confirmation(text, words):
    marker = lemma(words, "თუ")
    placement = lemma(words, "განთავსება")
    confirmation = lemma(words, "დადასტურება")
    if not marker.id < placement.id < confirmation.id:
        raise RuleMismatch("Unsupported conditional acknowledgment order")
    condition = between(words, marker.id, placement.id + 1)
    consequence = between(words, placement.id)
    recipient = nominal(condition, "nominative")
    order = nominal(condition, "dative")
    method = nominal(condition, "instrumental")
    provider = nominal(consequence, "ergative")
    receipt = nominal(consequence, "nominative")
    repeated_method = nominal(consequence, "instrumental")
    if receipt.lemma != "მიღება":
        raise RuleMismatch("Only acknowledgment of receipt is currently supported")
    possessive = one(
        consequence, lambda w: w.form == "მისი", "receipt's possessive reference"
    )
    necessity = lemma(consequence, "უნდა")
    b = Builder(text, words, "conditional_confirmation", confirmation)
    p = b.predicate(
        placement,
        "place_order",
        polarity=b.negation(condition, placement),
        scope="condition",
    )
    q = b.predicate(
        confirmation,
        "confirm",
        polarity=b.negation(consequence, confirmation),
        scope="required",
    )
    b.argument(p, recipient, "agent")
    order_entity = b.argument(p, order, "patient")
    b.argument(p, method, "instrument")
    provider_entity = b.argument(q, provider, "agent")
    receipt_entity = b.argument(q, receipt, "patient")
    b.argument(q, repeated_method, "instrument")
    b.edge(receipt_entity, order_entity, "theme")
    b.edge(b.node(possessive, "reference"), order_entity, "coreference")
    obligation = b.node(necessity, "operator", "obligation")
    b.edge(obligation, q, "scope")
    b.edge(obligation, provider_entity, "holder")
    conditional = b.node(marker, "operator", "condition")
    b.edge(conditional, p, "antecedent")
    b.edge(conditional, obligation, "consequent")
    for head, dependent, relation in [
        (confirmation, placement, "advcl"),
        (placement, marker, "mark"),
        (placement, recipient, "nsubj"),
        (placement, order, "obj"),
        (placement, method, "obl"),
        (confirmation, provider, "nsubj"),
        (confirmation, receipt, "obj"),
        (confirmation, repeated_method, "obl"),
        (receipt, possessive, "det:poss"),
        (confirmation, necessity, "aux"),
    ]:
        b.dep(head, dependent, relation)
    b.modifiers(between(words, marker.id, recipient.id + 1), recipient)
    b.modifiers(tuple(w for w in consequence if w.id <= provider.id), provider)
    b.modifiers(between(words, order.id, method.id + 1), method)
    b.modifiers(between(words, receipt.id, repeated_method.id + 1), repeated_method)
    b.comma(placement, placement, before=False)
    b.comma(repeated_method, repeated_method, before=False)
    for word in consequence:
        if word.pos == "adverb":
            b.dep(confirmation, word, "advmod")
            if word.lemma == "დაუყოვნებლივ":
                b.edge(q, b.node(word, "value", "immediate"), "timing")
    b.decision(
        [possessive],
        "order_reference",
        "The receipt's theme is the order in the condition, not the provider.",
    )
    b.decision(
        [necessity],
        "conditional_obligation",
        "The required confirmation is inside the consequence of თუ; neither action is asserted to have occurred.",
    )
    return b.finish()


def delivery_deadline(text, words):
    root = lemma(words, "ვალდებული")
    delivery = lemma(words, "მიწოდება")
    marker = lemma(words, "თუ")
    before = between(words, right=marker.id)
    exception = between(words, marker.id)
    actor = nominal(between(words, right=root.id), "nominative")
    receiver = nominal(before, "dative")
    goods = nominal(between(words, root.id), "nominative")
    provided = lemma(exception, "გათვალისწინებული")
    contract = nominal(exception, "instrumental")
    other = one(
        exception,
        lambda w: w.pos == "pronoun" and w.lemma == "რამე" and w.case == "nominative",
        "other contractual terms",
    )
    conclusion = lemma(before, "დადება")
    if not conclusion.bound_postposition or not conclusion.form.endswith("დან"):
        raise RuleMismatch("Deadline needs an explicit starting point in -დან")
    day = lemma(before, "დღე")
    number = one(
        before, lambda w: w.pos == "numeral" and w.form.isdecimal(), "deadline duration"
    )
    calendar = lemma(before, "კალენდარული")
    maximum = lemma(before, "არაუგვიანეს")
    delay = lemma(before, "დაყოვნება")
    contrast = lemma(before, "მაგრამ")
    b = Builder(text, words, "delivery_deadline_exception", root)
    p = b.predicate(delivery, "deliver", scope="required")
    actor_entity = b.argument(p, actor, "agent")
    b.argument(p, receiver, "recipient")
    b.argument(p, goods, "patient")
    obligation = b.node(root, "operator", "obligation")
    b.edge(obligation, p, "scope")
    b.edge(obligation, actor_entity, "holder")
    reference = b.predicate(conclusion, "conclude_contract", scope="temporal_reference")
    deadline = b.node(
        day,
        "operator",
        "deadline",
        tokens=(maximum.id, number.id, calendar.id, day.id),
        maximum=int(number.form),
        unit="calendar_day",
    )
    b.edge(deadline, p, "scope")
    b.edge(deadline, reference, "reference_event")
    q = b.predicate(
        provided,
        "provide_other_terms",
        polarity=b.negation(exception, provided),
        scope="condition",
    )
    b.argument(q, contract, "legal_basis")
    b.argument(q, other, "theme")
    conditional = b.node(marker, "operator", "condition")
    b.edge(conditional, q, "antecedent")
    b.edge(conditional, deadline, "consequent")
    for head, dependent, relation in [
        (root, actor, "nsubj"),
        (root, delivery, "xcomp"),
        (delivery, receiver, "iobj"),
        (delivery, goods, "obj"),
        (day, conclusion, "nmod"),
        (delay, day, "conj"),
        (day, number, "nummod"),
        (day, calendar, "amod"),
        (day, maximum, "advmod"),
        (day, provided, "advcl"),
        (provided, marker, "mark"),
        (provided, contract, "obl"),
        (provided, other, "nsubj:pass"),
    ]:
        b.dep(head, dependent, relation)
    temporal_start = max(
        (w.id for w in before if w.form == "," and w.id < conclusion.id),
        default=goods.id,
    )
    contract_head = nominal(between(words, temporal_start, conclusion.id), "genitive")
    b.dep(conclusion, contract_head, "nmod")
    b.argument(reference, contract_head, "theme")
    without = lemma(before, "გარეშე")
    b.dep(delivery, delay, "obl")
    b.dep(delay, without, "case")
    b.edge(
        p,
        b.node(delay, "value", "without_delay", tokens=(delay.id, without.id)),
        "manner",
    )
    for word in exception:
        if word.lemma == "ყოფნა":
            b.dep(provided, word, "cop")
        elif word.lemma == "სხვა":
            b.dep(other, word, "det")
    b.dep(day, contrast, "cc")
    b.comma(contrast, day)
    b.comma(marker, provided)
    b.decision(
        [root],
        "obligation",
        "The delivery actor is controlled by ვალდებული; this does not assert a delivery event.",
    )
    b.decision(
        [marker, provided],
        "deadline_condition",
        "The contractual qualification conditions the default deadline; it does not cancel the delivery obligation.",
    )
    return b.finish()
