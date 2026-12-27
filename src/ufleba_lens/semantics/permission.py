"""Permission constructions with controlled actors, references and comparisons."""

from ufleba_lens.semantics.builder import (
    Builder,
    RuleMismatch,
    between,
    lemma,
    nominal,
    one,
)


def _permission(b, holder, right, have, action, predicate):
    actor = b.node(holder)
    permission = b.node(have, "operator", "permission", tokens=(right.id, have.id))
    b.edge(permission, actor, "holder")
    b.edge(permission, predicate, "scope")
    b.edge(predicate, actor, "agent")
    b.dep(have, holder, "nsubj")
    b.dep(have, right, "obj")
    b.dep(have, action, "xcomp")
    b.decision(
        [right, have],
        "permission",
        "უფლება + აქვს licenses a permission reading rather than literal possession.",
    )
    b.decision(
        [holder, action],
        "controlled_agent",
        "The permission holder supplies the omitted actor of the dependent action.",
    )
    return actor, permission


def consent_withdrawal(text, words):
    have = lemma(words, "ქონა")
    right = lemma(between(words, right=have.id), "უფლება")
    holder = nominal(between(words, right=have.id), "dative")
    withdrawal = lemma(words, "გამოხმობა")
    form = lemma(words, "ფორმა")
    relative = one(
        words,
        lambda w: (
            w.pos == "pronoun" and w.lemma == "რომელი" and w.case == "instrumental"
        ),
        "instrumental relative pronoun",
    )
    if not have.id < withdrawal.id < form.id < relative.id:
        raise RuleMismatch("Unsupported consent-withdrawal clause order")
    main_scope = between(words, have.id, relative.id)
    relative_scope = between(words, relative.id)
    consent = nominal(between(words, have.id, withdrawal.id), "nominative")
    repeated_consent = nominal(relative_scope, "nominative")
    if any(
        w.pos in {"noun", "proper_noun"} and w.id != repeated_consent.id
        for w in relative_scope
    ):
        raise RuleMismatch(
            "An explicit additional nominal blocks controlled-agent inference"
        )
    if consent.lemma != repeated_consent.lemma:
        raise RuleMismatch("The repeated consent reference is not established")
    declaration = lemma(relative_scope, "განცხადება")
    same = lemma(main_scope, "იგივე")
    b = Builder(text, words, "permission_same_method", have)
    p = b.predicate(
        withdrawal,
        "withdraw_consent",
        polarity=b.negation(main_scope, withdrawal),
        scope="permitted",
    )
    q = b.predicate(
        declaration,
        "give_consent",
        polarity=b.negation(relative_scope, declaration),
        scope="relative_description",
    )
    actor, _ = _permission(b, holder, right, have, withdrawal, p)
    b.edge(q, actor, "agent")
    first_consent = b.argument(p, consent, "patient")
    second_consent = b.argument(q, repeated_consent, "patient")
    method = b.argument(p, form, "instrument")
    b.edge(q, method, "instrument")
    b.edge(second_consent, first_consent, "coreference")
    b.edge(b.node(relative, "reference"), method, "coreference")
    shared = b.node(same, "operator", "same_method")
    b.edge(shared, p, "first_event")
    b.edge(shared, q, "second_event")
    b.edge(shared, method, "method")
    for head, dependent, relation in [
        (withdrawal, consent, "obj"),
        (withdrawal, form, "obl"),
        (form, same, "det"),
        (form, declaration, "acl:relcl"),
        (declaration, relative, "obl"),
        (declaration, repeated_consent, "obj"),
    ]:
        b.dep(head, dependent, relation)
    b.modifiers(between(words, right=holder.id + 1), holder)
    b.comma(consent, withdrawal)
    b.comma(relative, declaration)
    b.decision(
        [relative],
        "shared_instrument",
        "რომლითაც refers to ფორმით; it is the means of the earlier declaration, not its actor.",
    )
    return b.finish()


def undersupply_refusal(text, words):
    have = lemma(words, "ქონა")
    right = lemma(between(words, right=have.id), "უფლება")
    holder = nominal(between(words, right=have.id), "dative")
    marker = lemma(words, "თუ")
    than = lemma(words, "ვიდრე")
    main = between(words, have.id, marker.id)
    condition = between(words, marker.id, than.id)
    comparison = between(words, than.id)
    refusal = lemma(main, "თქმა")
    no = lemma(main, "უარი")
    receipt = lemma(main, "მიღება")
    if not receipt.bound_postposition:
        raise RuleMismatch("Refusal needs an explicit receiving complement")
    goods = nominal(main, "genitive")
    delivery = lemma(condition, "მიწოდება")
    seller = nominal(condition, "ergative")
    supplied_goods = nominal(condition, "nominative")
    if supplied_goods.lemma != goods.lemma:
        raise RuleMismatch("The condition's goods are not the goods of the refusal")
    recipient = one(
        condition,
        lambda w: (
            w.pos == "pronoun" and w.case == "dative" and not w.bound_postposition
        ),
        "dative recipient reference",
    )
    amount = lemma(condition, "რაოდენობა")
    less = lemma(condition, "ნაკლები")
    standard_ref = one(
        condition,
        lambda w: w.pos == "pronoun" and w.bound_postposition,
        "comparison standard reference",
    )
    specified = lemma(comparison, "გათვალისწინებული")
    expected_ref = one(
        comparison,
        lambda w: w.pos == "pronoun" and w.case == "nominative",
        "contractual quantity reference",
    )
    contract = nominal(comparison, "instrumental")
    b = Builder(text, words, "conditional_quantity_refusal", have)
    p = b.predicate(
        refusal, "refuse_receipt", polarity=b.negation(main, refusal), scope="permitted"
    )
    actor, permission = _permission(b, holder, right, have, refusal, p)
    reception = b.predicate(receipt, "receive", scope="refusal_target")
    first_goods = b.argument(reception, goods, "patient")
    b.edge(reception, actor, "recipient")
    b.edge(p, reception, "theme")
    q = b.predicate(
        delivery, "deliver", polarity=b.negation(condition, delivery), scope="condition"
    )
    b.argument(q, seller, "agent")
    second_goods = b.argument(q, supplied_goods, "patient")
    b.edge(second_goods, first_goods, "coreference")
    b.edge(q, actor, "recipient")
    b.edge(b.node(recipient, "reference"), actor, "coreference")
    actual = b.node(amount, "value", "delivered_quantity")
    expected = b.node(expected_ref, "value", "contractual_quantity")
    b.edge(q, actual, "quantity")
    standard = b.predicate(
        specified,
        "specify_quantity",
        polarity=b.negation(comparison, specified),
        scope="comparison_standard",
    )
    b.edge(standard, expected, "theme")
    b.argument(standard, contract, "legal_basis")
    b.edge(b.node(standard_ref, "reference"), expected, "coreference")
    b.edge(b.node(expected_ref, "reference"), expected, "coreference")
    comparison_node = b.node(less, "operator", "less_than")
    b.edge(comparison_node, actual, "left")
    b.edge(comparison_node, expected, "right")
    b.edge(comparison_node, standard, "standard_description")
    conditional = b.node(marker, "operator", "condition")
    b.edge(conditional, q, "antecedent")
    b.edge(conditional, comparison_node, "antecedent")
    b.edge(conditional, permission, "consequent")
    for head, dependent, relation in [
        (refusal, no, "obj"),
        (refusal, receipt, "obl"),
        (receipt, goods, "nmod"),
        (have, delivery, "advcl"),
        (delivery, marker, "mark"),
        (delivery, seller, "nsubj"),
        (delivery, recipient, "iobj"),
        (delivery, supplied_goods, "obj"),
        (delivery, amount, "obl"),
        (amount, less, "amod"),
        (less, standard_ref, "obl"),
        (less, specified, "advcl"),
        (specified, than, "mark"),
        (specified, expected_ref, "nsubj:pass"),
        (specified, contract, "obl"),
    ]:
        b.dep(head, dependent, relation)
    for word in comparison:
        if word.lemma == "ყოფნა":
            b.dep(specified, word, "cop")
    b.comma(marker, delivery)
    b.comma(than, specified)
    b.decision(
        [no, refusal],
        "refusal",
        "უარი + თქმა forms a refusal predicate, not a literal speech event.",
    )
    b.decision(
        [recipient],
        "buyer_recipient",
        "The supplied seller–goods–recipient frame links მას to the permission holder, not to the seller.",
    )
    b.decision(
        [standard_ref, expected_ref],
        "contractual_quantity",
        "The comparison standard is the contractual quantity; it remains distinct from the delivered quantity.",
    )
    return b.finish()
