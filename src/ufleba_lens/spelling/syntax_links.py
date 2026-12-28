"""Conservative local syntax links for automatic grammar checks.

Roles come from reviewed verb senses and animate/domain noun classes, never
from first/nearest-noun position. Unknown words, extra heads, quotes, attached
endings and competing grammatical roles block inference.
"""

from ufleba_lens.spelling.grammar_rules.context import is_bare_reading
from ufleba_lens.spelling.models import ClauseLink, ModifierLink
from ufleba_lens.spelling.rules import CLAUSE_BOUNDARIES, POSTPOSITIONS

ACTORS = {"მოვაჭრე", "მომხმარებელი", "გამყიდველი", "მყიდველი", "კურიერი"}
OBJECTS = {
    "ნივთი",
    "პროდუქტი",
    "საქონელი",
    "ამანათი",
    "შეკვეთა",
    "წიგნი",
    "ტელეფონი",
    "ავეჯი",
    "თანხა",
    "ხელშეკრულება",
}
TRANSITIVE_SENSES = {
    "დაბრუნება": {"დააბრუნებს"},
    "მიღება": {"მიიღებს"},
    "გაგზავნა": {"გაგზავნის"},
    "გამოგზავნა": {"გამოგზავნის"},
    "შეცვლა": {"შეცვლის"},
    "დადასტურება": {"დაადასტურებს"},
    "შეძენა": {"შეიძენს"},
    "ყიდვა": {"იყიდის", "ყიდულობს"},
    "მოტანა": {"მოიტანს", "მომიტანს"},
    "მიტანა": {"მიიტანს"},
}


def clause_scopes(context):
    begin = 0
    for end in range(len(context.tokens) + 1):
        if end < len(context.tokens) and context.words[end] not in CLAUSE_BOUNDARIES:
            continue
        scope = range(begin, end)
        begin = end + 1
        if scope and not any(i in context.quoted for i in scope):
            yield scope


def _noun_class(readings, lemmas):
    nouns = [a for a in readings if a.part_of_speech == "noun"]
    # A domain actor such as მოვაჭრე also has dictionary adjective readings.
    # The reviewed actor/object frame licenses its nominal reading; unrelated
    # noun senses or finite readings still block the inference.
    return (
        bool(nouns)
        and all(
            a.part_of_speech in {"noun", "adjective"} and a.lemma in lemmas
            for a in readings
        )
        and all(
            a.part_of_speech == "noun"
            and a.lemma in lemmas
            and a.feature("case") in {"nominative", "ergative", "dative"}
            and is_bare_reading(a)
            for a in nouns
        )
    )


def infer_clause_links(context, supplied_links=()):
    # A conjunction may coordinate heads rather than independent clauses.
    # Without a coordination parser, do not infer a one-actor frame here.
    if any(word in {"და", "ან"} for word in context.words):
        return
    supplied = {link.predicate for link in supplied_links}
    for scope in clause_scopes(context):
        if any(not context.readings[i] and context.words[i].isalpha() for i in scope):
            continue
        predicates = [
            i
            for i in scope
            if any(a.feature("verb_form") == "finite" for a in context.readings[i])
        ]
        if len(predicates) != 1 or predicates[0] in supplied:
            continue
        predicate = predicates[0]
        verbs = context.verb_readings(context.words[predicate])
        if not verbs or any(
            a.source_citation not in TRANSITIVE_SENSES.get(a.lemma, ())
            or a.features.person != 3
            or a.features.inverted
            or a.features.screeve not in {"present", "future", "aorist", "optative"}
            or a.features.object_person not in {None, 3}
            for a in verbs
        ):
            continue
        heads = [
            i
            for i in scope
            if any(
                a.part_of_speech in {"noun", "proper_noun"} for a in context.readings[i]
            )
        ]
        actors = [i for i in heads if _noun_class(context.readings[i], ACTORS)]
        objects = [i for i in heads if _noun_class(context.readings[i], OBJECTS)]
        if len(heads) != 2 or len(actors) != 1 or len(objects) != 1:
            continue
        if any(
            context.words[i] in POSTPOSITIONS
            or any(a.part_of_speech == "pronoun" for a in context.readings[i])
            for i in scope
        ):
            continue
        yield ClauseLink(predicate, actors[0], objects[0])


def infer_modifier_links(context, supplied_links=()):
    supplied = {link.modifier for link in supplied_links}
    for head in range(len(context.tokens)):
        readings = context.readings[head]
        if (
            head in context.quoted
            or not readings
            or not all(
                a.part_of_speech in {"noun", "proper_noun"} and is_bare_reading(a)
                for a in readings
            )
        ):
            continue
        # A genitive modifier or postposition can change local phrase structure.
        if head + 1 < len(context.tokens) and context.words[head + 1] in POSTPOSITIONS:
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
