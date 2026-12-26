"""Infer a goods object only in short, unambiguous purchase/delivery clauses.

The reviewed transitive senses of შეძენა, ყიდვა, მოტანა and მიტანა take a
nominative object in the aorist/optative. First/second-person subject agreement
and a single inanimate goods noun support this limited inference. Human nouns,
other verbs, inversion, multiple nominal heads and postpositional phrases do
not qualify. This is a domain rule, not a general dependency parser.

Lexical senses: https://www.ganmarteba.ge/word/შეძენა and /word/მოტანა.
Case frame: https://georgian.se/kartuli/LECT/Lect07/Lect07.html.
"""

from ufleba_lens.spelling.models import ClauseLink
from ufleba_lens.spelling.rules import CLAUSE_BOUNDARIES, POSTPOSITIONS, SUBJECTS
from ufleba_lens.text import normalize, quoted_token_indices

# Match the source citation as well as the lemma: the same masdar can name
# different voices/valencies (e.g. შეიძენს versus შეეძინება).
_VERBS = {
    "შეძენა": {"შეიძენს"},
    "ყიდვა": {"იყიდის", "ყიდულობს"},
    "მოტანა": {"მოიტანს", "მომიტანს"},
    "მიტანა": {"მიიტანს"},
}
_GOODS = {
    "ნივთი",
    "პროდუქტი",
    "საქონელი",
    "ამანათი",
    "შეკვეთა",
    "წიგნი",
    "ტელეფონი",
    "ავეჯი",
}
_POSSESSIVES = {"ჩემი", "შენი", "მისი", "ჩვენი", "თქვენი", "მათი"}


def infer_object_links(tokens, readings, verb_lookup, *, supplied_links=()):
    words = [normalize(t.form) for t in tokens]
    quoted = quoted_token_indices(tokens)
    supplied = {link.predicate for link in supplied_links}
    begin = 0
    for end in range(len(tokens) + 1):
        if end < len(tokens) and words[end] not in CLAUSE_BOUNDARIES:
            continue
        scope = range(begin, end)
        begin = end + 1
        if any(i in quoted or not readings[i] and words[i].isalpha() for i in scope):
            continue
        predicates = [
            i
            for i in scope
            if any(a.feature("verb_form") == "finite" for a in readings[i])
        ]
        if len(predicates) != 1 or predicates[0] in supplied:
            continue
        predicate = predicates[0]
        verbs = verb_lookup(words[predicate])
        if not verbs or any(
            a.source_citation not in _VERBS.get(a.lemma, ())
            or a.features.inverted
            or a.features.screeve not in {"aorist", "optative"}
            or a.features.person not in {1, 2}
            or a.features.number is None
            or a.features.object_role != "indirect_object"
            and a.features.object_person not in {None, 3}
            for a in verbs
        ):
            continue
        heads = [
            i
            for i in scope
            if any(a.part_of_speech in {"noun", "proper_noun"} for a in readings[i])
        ]
        if len(heads) != 1:
            continue
        head = heads[0]
        nouns = [
            a for a in readings[head] if a.part_of_speech in {"noun", "proper_noun"}
        ]
        if (
            any(
                a.part_of_speech != "noun"
                or a.lemma not in _GOODS
                or a.feature("case") not in {"nominative", "ergative", "dative"}
                or a.feature("postposition")
                or a.feature("clitic")
                or a.feature("copula_person")
                or any(
                    m.kind == "clitic" for d in a.decompositions for m in d.morphemes
                )
                for a in nouns
            )
            or head + 1 < end
            and words[head + 1] in POSTPOSITIONS
        ):
            continue
        pronouns = [
            i for i in scope if any(a.part_of_speech == "pronoun" for a in readings[i])
        ]
        if any(
            words[i] not in _POSSESSIVES
            and any(
                SUBJECTS.get(words[i]) != (a.features.person, a.features.number)
                for a in verbs
            )
            for i in pronouns
        ):
            continue
        yield ClauseLink(predicate, direct_object=head)
