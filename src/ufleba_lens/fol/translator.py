"""Semantic actions over a complete controlled parse; no gold/example lookup."""

from dataclasses import dataclass

from ufleba_lens.fol.formula import Formula, Term, atom, conjunction, quantify
from ufleba_lens.fol.grammar import (
    GLOSSARY,
    GrammarMismatch,
    Parsed,
    ScopeAmbiguity,
    parse,
)


@dataclass(frozen=True)
class Translation:
    text: str
    status: str
    formula: Formula | None = None
    syntax: Parsed | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self):
        used = set()
        if self.syntax:
            for phrase in (
                self.syntax.subject,
                self.syntax.predicate,
                self.syntax.condition,
            ):
                if phrase:
                    used.update(phrase.symbols)
                    if phrase.action:
                        used.add(phrase.action)
        return {
            "text": self.text,
            "status": self.status,
            "input_mode": "controlled_syntax_directed",
            "construction": self.syntax.construction if self.syntax else None,
            "formula": self.formula.to_dict() if self.formula else None,
            "unicode": self.formula.render() if self.formula else None,
            "ascii": self.formula.render(ascii=True) if self.formula else None,
            "syntax": self.syntax.to_dict() if self.syntax else None,
            "glossary": {s: GLOSSARY[s] for s in sorted(used)},
            "notes": self.notes,
        }


def _property(phrase, variable, *, concord=False):
    terms = (
        (variable, Term(phrase.action, "constant")) if phrase.action else (variable,)
    )
    result = atom(phrase.symbols[0], *terms)
    return (
        Formula("not", children=(result,))
        if phrase.negative and not concord
        else result
    )


def compile_formula(syntax):
    """Quantifier scope follows syntax; obligation never implies performance."""
    x = Term("x")
    guard = conjunction(*(atom(symbol, x) for symbol in syntax.subject.symbols))
    kind = syntax.construction
    if kind in {"existential", "negative_existential"}:
        result = quantify("exists", "x", guard)
        if kind == "negative_existential":
            result = Formula("not", children=(result,))
    elif kind == "negative_universal":
        result = Formula(
            "not",
            children=(
                quantify(
                    "exists",
                    "x",
                    conjunction(guard, _property(syntax.predicate, x, concord=True)),
                ),
            ),
        )
    else:
        antecedent = (
            conjunction(guard, _property(syntax.condition, x))
            if syntax.condition
            else guard
        )
        consequent = _property(syntax.predicate, x)
        result = quantify(
            "forall", "x", Formula("implies", children=(antecedent, consequent))
        )
    return result.validate()


def translate(text):
    try:
        syntax = parse(text)
    except GrammarMismatch as error:
        return Translation(
            text,
            "ambiguous" if isinstance(error, ScopeAmbiguity) else "unsupported",
            notes=(
                str(error),
                "No formula was generated without a unique supported interpretation.",
            ),
        )
    notes = [
        "A complete controlled parse is translated compositionally. Formula symbols have the meanings listed in the glossary; no truth or legal-validity judgment is made."
    ]
    if syntax.construction in {"conditional", "obligation"}:
        notes.append(
            "Generic rule reading: the subject class is universally quantified. This explicit modeling choice does not assert that instances exist."
        )
    if syntax.construction == "negative_universal":
        notes.append(
            "არცერთი ... არ is negative concord: it contributes one logical negation, not two."
        )
    if any(p and p.action for p in (syntax.predicate, syntax.condition)):
        notes.append(
            "ObligedTo(holder, action_type) is an ordinary first-order relation over an action-type constant. An obligation does not assert execution; full modal/deontic semantics are outside this representation."
        )
    return Translation(text, "supported", compile_formula(syntax), syntax, tuple(notes))
