"""Small graph-building helpers shared by construction rules."""

from ufleba_lens.semantics.models import Analysis, Decision, Dependency, Edge, Node


class RuleMismatch(ValueError):
    """The input does not license one of the deliberately supported structures."""


class Ambiguous(RuleMismatch):
    """Several analyses satisfy a role; do not choose the nearest word."""


def one(words, predicate, description):
    candidates = [w for w in words if predicate(w)]
    if len(candidates) > 1:
        raise Ambiguous(f"Competing candidates for {description}")
    if not candidates:
        raise RuleMismatch(f"Missing supported {description}")
    return candidates[0]


def lemma(words, value):
    return one(words, lambda w: value in w.lemmas, value)


def nominal(words, case):
    return one(
        words,
        lambda w: (
            w.pos in {"noun", "proper_noun"}
            and w.case == case
            and not w.bound_postposition
        ),
        case + " nominal",
    )


def between(words, left=0, right=None):
    return tuple(w for w in words if left < w.id < (right or len(words) + 1))


class Builder:
    def __init__(self, text, words, rule, root):
        self.text, self.words, self.rule, self.root = text, words, rule, root
        self.nodes, self.edges, self.dependencies, self.decisions = {}, set(), {}, []
        self.dep(0, root, "root")

    def node(
        self, word, kind="entity", label=None, *, prefix=None, tokens=None, **properties
    ):
        identifier = (
            prefix
            or {
                "entity": "e",
                "predicate": "p",
                "operator": "o",
                "reference": "r",
                "value": "v",
            }[kind]
        ) + str(word.id)
        node = Node(
            identifier,
            kind,
            label or (word.form if kind == "reference" else word.lemma),
            tokens or (word.id,),
            tuple(sorted(properties.items())),
        )
        previous = self.nodes.get(identifier)
        if previous is not None and previous != node:
            raise RuleMismatch(
                "Conflicting semantic interpretations of one source span"
            )
        self.nodes[identifier] = node
        return identifier

    def predicate(self, word, sense, *, polarity="positive", scope="generic"):
        return self.node(
            word,
            "predicate",
            sense,
            polarity=polarity,
            scope=scope,
            actuality="not_asserted",
        )

    def edge(self, source, target, relation):
        self.edges.add(Edge(source, target, relation))

    def dep(self, head, dependent, relation):
        head = head if type(head) is int else head.id
        dependent = dependent if type(dependent) is int else dependent.id
        edge = Dependency(head, dependent, relation)
        if dependent in self.dependencies and self.dependencies[dependent] != edge:
            raise Ambiguous("Competing dependency attachments")
        self.dependencies[dependent] = edge

    def argument(self, predicate, word, role):
        entity = self.node(word)
        self.edge(predicate, entity, role)
        return entity

    def comma(self, word, head, *, before=True):
        """Attach a clause/phrase boundary comma to that unit's content head."""
        identifier = word.id - 1 if before else word.id + 1
        for token in self.words:
            if token.id == identifier and token.form == ",":
                self.dep(head, token, "punct")

    def decision(self, words, interpretation, reason):
        self.decisions.append(
            Decision(tuple(w.id for w in words), interpretation, reason)
        )

    def modifiers(self, words, head):
        """Attach only local noun-phrase modifiers, never select a core role."""
        words = tuple(words)
        for i, word in enumerate(words):
            if word.id == head.id or word.id in self.dependencies:
                continue
            following = words[i + 1 :]
            next_noun = next(
                (w for w in following if w.pos in {"noun", "proper_noun"}), head
            )
            if word.pos == "adjective":
                self.dep(next_noun, word, "amod")
                self.edge(self.node(next_noun), self.node(word, "value"), "attribute")
            elif word.pos == "numeral":
                self.dep(next_noun, word, "nummod")
            elif word.case == "genitive" and word.pos == "noun":
                self.dep(head, word, "nmod")
                self.edge(self.node(head), self.node(word), "nominal_modifier")

    def negation(self, scope, head):
        cues = [w for w in scope if w.normalized_form == "არ"]
        if len(cues) > 1 or any(
            w.normalized_form in {"ვერ", "ნუ", "არცერთი"} for w in scope
        ):
            raise RuleMismatch("Unsupported negation scope")
        for cue in cues:
            intervening = [w for w in scope if cue.id < w.id < head.id]
            if cue.id > head.id or any(
                w.pos not in {"auxiliary_verb", "adverb"} or w.normalized_form == "უნდა"
                for w in intervening
            ):
                raise RuleMismatch(
                    "Negation attachment or modal scope is not uniquely supported"
                )
            self.dep(head, cue, "advmod:neg")
        return "negative" if cues else "positive"

    def finish(self):
        for word in self.words:
            if word.pos == "punctuation" and word.id not in self.dependencies:
                self.dep(self.root, word, "punct")
        unresolved = set(range(1, len(self.words) + 1)) - self.dependencies.keys()
        if any(
            w.id in unresolved
            and (
                w.finite
                or w.normalized_form
                in {
                    "თუ",
                    "რომ",
                    "უნდა",
                    "არ",
                    "ვერ",
                    "ნუ",
                    "მაგრამ",
                    "ვიდრე",
                    "ან",
                    "და",
                }
            )
            for w in self.words
        ):
            raise RuleMismatch("Unsupported additional predicate or scope operator")
        return Analysis(
            self.text,
            tuple(w.form for w in self.words),
            "partial" if unresolved else "supported",
            self.rule,
            tuple(sorted(self.dependencies.values(), key=lambda d: d.dependent)),
            tuple(self.nodes.values()),
            tuple(sorted(self.edges, key=lambda e: (e.source, e.relation, e.target))),
            tuple(self.decisions),
            (
                "Construction rules infer structure and meaning from supplied word readings.",
                "Surface-token graph: bound copulas/postpositions remain inside their hosts.",
                "Events are not asserted to have occurred; scope operators must be preserved.",
            ),
        ).validate()
