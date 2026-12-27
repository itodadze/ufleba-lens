import pytest

from ufleba_lens.fol.formula import Formula, Term, atom, quantify


def test_closed_scope_and_first_order_terms():
    x, y = Term("x"), Term("y")
    formula = quantify("forall", "x", quantify("exists", "y", atom("Related", x, y)))
    assert formula.validate() is formula
    assert formula.render(ascii=True) == "forall x. exists y. Related(x, y)"
    assert formula.to_dict()["children"][0]["variable"] == "y"


@pytest.mark.parametrize(
    "formula",
    [
        atom("Item", Term("x")),
        atom("item", Term("a", "constant")),
        atom("Item", Term("a; bad", "constant")),
        atom("Item", Term("a", "unknown")),
        atom(
            "ObligedTo",
            Term("actor", "constant"),
            atom("Protect", Term("data", "constant")),
        ),
        Formula("not", children=()),
        Formula("implies", children=(atom("Item", Term("a", "constant")),)),
        Formula("forall", children=(atom("Item", Term("x")),), variable="wrong name"),
        Formula("magic", children=()),
        Formula(
            "and",
            children=(
                atom("P", Term("a", "constant")),
                atom("P", Term("a", "constant"), Term("b", "constant")),
            ),
        ),
        quantify("forall", "x", quantify("exists", "x", atom("Item", Term("x")))),
        quantify("forall", "x", atom("Item", Term("x", "constant"))),
    ],
)
def test_malformed_formulas_and_unbound_or_captured_variables_are_rejected(formula):
    with pytest.raises((TypeError, ValueError)):
        formula.validate()
