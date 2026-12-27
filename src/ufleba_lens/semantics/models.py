"""Surface-token dependencies and a separate, source-anchored meaning graph.

Graphs describe what a sentence says. Extracted events are not asserted to have
happened, and an obligation/permission is not converted into a completed action.
Bound copulas/postpositions retain the corpus's surface-token convention; these
are core dependencies, not a complete component-level Universal Dependencies tree.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    label: str
    tokens: tuple[int, ...]
    properties: tuple[tuple[str, str | int | bool], ...] = ()

    def to_dict(self):
        return {**asdict(self), "properties": dict(self.properties)}


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    relation: str


@dataclass(frozen=True)
class Dependency:
    head: int
    dependent: int
    relation: str


@dataclass(frozen=True)
class Decision:
    tokens: tuple[int, ...]
    interpretation: str
    reason: str


@dataclass(frozen=True)
class Analysis:
    text: str
    token_forms: tuple[str, ...]
    status: str
    rule: str | None = None
    dependencies: tuple[Dependency, ...] = ()
    nodes: tuple[Node, ...] = ()
    edges: tuple[Edge, ...] = ()
    decisions: tuple[Decision, ...] = ()
    notes: tuple[str, ...] = ()
    input_mode: str = "reviewed_corpus_morphology"

    @property
    def unattached_tokens(self):
        attached = {d.dependent for d in self.dependencies}
        return tuple(
            i for i in range(1, len(self.token_forms) + 1) if i not in attached
        )

    def validate(self):
        if self.input_mode not in {"reviewed_corpus_morphology", "automatic_fst"}:
            raise ValueError("Unknown semantic input mode")
        if self.status not in {"supported", "partial", "ambiguous", "unsupported"}:
            raise ValueError("Unknown semantic analysis status")
        valid = set(range(1, len(self.token_forms) + 1))
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Semantic node IDs must be unique")
        for node in self.nodes:
            if (
                node.kind
                not in {"entity", "predicate", "operator", "reference", "value"}
                or not node.label
                or not node.tokens
                or any(type(i) is not int or i not in valid for i in node.tokens)
            ):
                raise ValueError(
                    "Semantic nodes need valid kinds, labels and token anchors"
                )
            if len(dict(node.properties)) != len(node.properties):
                raise ValueError("Semantic properties must have unique names")
            if node.kind == "predicate" and (
                dict(node.properties).get("actuality") != "not_asserted"
                or dict(node.properties).get("polarity") not in {"positive", "negative"}
            ):
                raise ValueError("Predicate actuality and polarity must be explicit")
        for edge in self.edges:
            if edge.source not in ids or edge.target not in ids or not edge.relation:
                raise ValueError("Semantic edges must reference existing nodes")
        parents = {}
        for dep in self.dependencies:
            if (
                type(dep.head) is not int
                or type(dep.dependent) is not int
                or dep.head not in valid | {0}
                or dep.dependent not in valid
                or dep.head == dep.dependent
                or dep.dependent in parents
                or not dep.relation
                or (dep.head == 0) != (dep.relation == "root")
            ):
                raise ValueError("Dependencies need valid, unique heads")
            parents[dep.dependent] = dep.head
        if parents and sum(head == 0 for head in parents.values()) != 1:
            raise ValueError("A dependency graph needs exactly one root")
        for start in parents:
            seen = set()
            current = start
            while current:
                if current in seen or current not in parents:
                    raise ValueError(
                        "Dependencies must be acyclic and connected to root"
                    )
                seen.add(current)
                current = parents[current]
        for decision in self.decisions:
            if (
                not decision.tokens
                or any(type(i) is not int or i not in valid for i in decision.tokens)
                or not decision.reason
            ):
                raise ValueError("Sense decisions need source anchors and explanations")
        if self.status == "supported" and self.unattached_tokens:
            raise ValueError(
                "Supported dependency graphs must cover all surface tokens"
            )
        if self.status in {"unsupported", "ambiguous"} and (
            self.nodes or self.edges or self.dependencies
        ):
            raise ValueError("Unresolved analyses must not expose a guessed graph")
        return self

    def to_dict(self):
        self.validate()
        return {
            "text": self.text,
            "tokens": [
                {"id": i, "form": form} for i, form in enumerate(self.token_forms, 1)
            ],
            "status": self.status,
            "rule": self.rule,
            "input_mode": self.input_mode,
            "dependency_level": "core_surface_token_dependencies",
            "dependencies": [asdict(d) for d in self.dependencies],
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
            "decisions": [asdict(d) for d in self.decisions],
            "unattached_tokens": self.unattached_tokens,
            "notes": self.notes,
        }
