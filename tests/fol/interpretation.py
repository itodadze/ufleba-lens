"""Small explicit finite structures for semantic unit checks, not a prover."""


def holds(formula, domain, relations, constants=None):
    formula.validate()
    constants = constants or {}

    def visit(node, bindings):
        if node.op == "predicate":
            arguments = tuple(
                bindings[t.name] if t.kind == "variable" else constants[t.name]
                for t in node.terms
            )
            return arguments in relations[node.name]
        if node.op == "not":
            return not visit(node.children[0], bindings)
        if node.op == "and":
            return all(visit(c, bindings) for c in node.children)
        if node.op == "or":
            return any(visit(c, bindings) for c in node.children)
        if node.op == "implies":
            return not visit(node.children[0], bindings) or visit(
                node.children[1], bindings
            )
        values = (
            visit(node.children[0], {**bindings, node.variable: member})
            for member in domain
        )
        return all(values) if node.op == "forall" else any(values)

    return visit(formula, {})
