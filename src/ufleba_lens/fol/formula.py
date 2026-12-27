"""Immutable first-order syntax, scope validation and readable serialization.

Predicates take terms, never formulas. The obligation representation uses an
ordinary relation and an action-type constant, not a modal operator pretending
to be first-order syntax. This module does not decide logical validity.
"""

import re
from dataclasses import asdict, dataclass

_TERM_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_PREDICATE_NAME = re.compile(r"[A-Z][A-Za-z0-9_]*\Z")


@dataclass(frozen=True)
class Term:
    name: str
    kind: str = "variable"

    def validate(self):
        if (
            self.kind not in {"variable", "constant"}
            or not isinstance(self.name, str)
            or not _TERM_NAME.fullmatch(self.name)
        ):
            raise ValueError("Terms need a variable/constant kind and a simple name")


@dataclass(frozen=True)
class Formula:
    op: str
    name: str | None = None
    terms: tuple[Term, ...] = ()
    children: tuple["Formula", ...] = ()
    variable: str | None = None

    def validate(self, *, closed=True):
        signature = {}

        def visit(node, bound):
            if not isinstance(node, Formula):
                raise TypeError("Formula children must be formulas")
            if not isinstance(node.children, tuple) or not isinstance(
                node.terms, tuple
            ):
                raise TypeError("Formula children and terms must be immutable tuples")
            if node.op == "predicate":
                if (
                    node.children
                    or node.variable is not None
                    or not isinstance(node.name, str)
                    or not _PREDICATE_NAME.fullmatch(node.name)
                    or not node.terms
                ):
                    raise ValueError(
                        "Predicates need a name and nonempty term arguments"
                    )
                previous = signature.setdefault(node.name, len(node.terms))
                if previous != len(node.terms):
                    raise ValueError("A predicate must have a consistent arity")
                for term in node.terms:
                    if not isinstance(term, Term):
                        raise TypeError("Predicates take terms, not formulas")
                    term.validate()
                    if term.kind == "constant" and term.name in bound:
                        raise ValueError(
                            "Constant names must not collide with bound variables"
                        )
                    if closed and term.kind == "variable" and term.name not in bound:
                        raise ValueError(f"Unbound variable: {term.name}")
                return
            if node.name is not None or node.terms:
                raise ValueError("Only predicates take names and term arguments")
            if node.op in {"forall", "exists"}:
                if (
                    len(node.children) != 1
                    or not isinstance(node.variable, str)
                    or not _TERM_NAME.fullmatch(node.variable)
                ):
                    raise ValueError("Quantifiers need one body and a variable")
                if node.variable in bound:
                    raise ValueError("Use distinct variable names instead of shadowing")
                visit(node.children[0], bound | {node.variable})
                return
            arity_ok = (
                (node.op == "not" and len(node.children) == 1)
                or (node.op == "implies" and len(node.children) == 2)
                or (node.op in {"and", "or"} and len(node.children) >= 2)
            )
            if node.variable is not None or not arity_ok:
                raise ValueError("Invalid logical operator or operand count")
            for child in node.children:
                visit(child, bound)

        visit(self, set())
        return self

    def render(self, *, ascii=False):
        self.validate(closed=False)

        def show(node):
            if node.op == "predicate":
                return f"{node.name}({', '.join(t.name for t in node.terms)})"
            if node.op in {"forall", "exists"}:
                prefix = (
                    node.op + " " if ascii else {"forall": "∀", "exists": "∃"}[node.op]
                )
                return f"{prefix}{node.variable}. {show(node.children[0])}"
            if node.op == "not":
                return ("not " if ascii else "¬") + f"({show(node.children[0])})"
            separator = {
                "and": " & " if ascii else " ∧ ",
                "or": " | " if ascii else " ∨ ",
                "implies": " -> " if ascii else " → ",
            }[node.op]
            return "(" + separator.join(show(child) for child in node.children) + ")"

        return show(self)

    def to_dict(self):
        self.validate()
        return asdict(self)


def atom(name, *terms):
    return Formula("predicate", name=name, terms=tuple(terms))


def conjunction(*children):
    flat = tuple(
        c
        for child in children
        for c in (child.children if child.op == "and" else (child,))
    )
    return flat[0] if len(flat) == 1 else Formula("and", children=flat)


def quantify(op, variable, body):
    return Formula(op, children=(body,), variable=variable)
