"""A restrictive relative clause qualifying a nominal invalidity judgment.

Dependency convention: https://universaldependencies.org/workgroups/newdoc/relative_clauses
Bound copulas: https://universaldependencies.org/ka/dep/cop.html
"""

from ufleba_lens.semantics.builder import (
    Builder,
    RuleMismatch,
    between,
    lemma,
    nominal,
    one,
)

# The FST's unprefixed masdar რღვევა and the corpus's prefixed დარღვევა
# share the violation reading in this legal relative-clause frame.
_TRANSITIVE_SENSES = {
    "შეზღუდვა": "restrict",
    "დარღვევა": "violate",
    "რღვევა": "violate",
}


def relative_judgment(text, words):
    relative = one(
        words,
        lambda w: w.pos == "pronoun" and w.lemma == "რომელი" and w.case == "nominative",
        "nominative relative pronoun",
    )
    root = lemma(words, "ბათილი")
    if relative.id > root.id:
        raise RuleMismatch("Relative clause must qualify the nominal judgment")
    commas = [w.id for w in words if w.form == ","]
    opening = max((i for i in commas if i < relative.id), default=0)
    closing = min((i for i in commas if i > relative.id), default=root.id)
    subject_scope = between(words, right=opening or relative.id)
    clause = between(words, relative.id, closing)
    antecedent = nominal(subject_scope, "nominative")
    verb = one(
        clause,
        lambda w: w.pos == "verb" and w.finite and w.lemma in _TRANSITIVE_SENSES,
        "reviewed relative-clause predicate",
    )
    patient = nominal(clause, "dative")
    b = Builder(text, words, "restrictive_relative_judgment", root)
    main_scope = between(words, closing)
    judgment = b.predicate(root, "invalid", polarity=b.negation(main_scope, root))
    restriction = b.predicate(
        verb,
        _TRANSITIVE_SENSES[verb.lemma],
        polarity=b.negation(clause, verb),
        scope="restrictive_relative",
    )
    entity = b.argument(judgment, antecedent, "theme")
    b.edge(
        restriction, entity, "cause"
    )  # An inanimate condition is not an intentional agent.
    rights = b.argument(restriction, patient, "patient")
    ref = b.node(relative, "reference")
    b.edge(ref, entity, "coreference")
    scope = b.node(relative, "operator", "restrictive_relative")
    b.edge(scope, restriction, "restriction")
    b.edge(scope, judgment, "statement")
    b.dep(root, antecedent, "nsubj")
    b.dep(antecedent, verb, "acl:relcl")
    b.dep(verb, relative, "nsubj")
    b.dep(verb, patient, "obj")
    b.comma(relative, verb)
    if closing <= len(words) and words[closing - 1].form == ",":
        b.dep(verb, closing, "punct")
    b.modifiers(subject_scope, antecedent)
    object_scope = tuple(w for w in clause if verb.id < w.id <= patient.id)
    genitives = [w for w in object_scope if w.pos == "noun" and w.case == "genitive"]
    if len(genitives) == 1:
        owner = b.node(genitives[0])
        b.edge(rights, owner, "holder")
        b.dep(patient, genitives[0], "nmod")
    participles = [w for w in object_scope if w.lemma == "დადგენილი"]
    if participles:
        established = one(participles, lambda w: True, "establishing participle")
        authority = nominal(object_scope, "instrumental")
        predicate = b.predicate(established, "establish", scope="nominal_modifier")
        b.edge(predicate, rights, "patient")
        b.argument(predicate, authority, "authority")
        b.dep(patient, established, "acl")
        b.dep(established, authority, "obl")
    b.modifiers(object_scope, patient)
    for copula in main_scope:
        if copula.id != root.id and copula.lemma == "ყოფნა":
            b.dep(root, copula, "cop")
    b.decision(
        [relative],
        "relative_subject",
        "The nominative relative subject refers to the unique nominative antecedent, not the adjacent genitive modifier.",
    )
    b.decision(
        [root],
        "invalidity_judgment",
        "ბათილი is the nominal predicate; the copula does not introduce a separate action.",
    )
    return b.finish()
