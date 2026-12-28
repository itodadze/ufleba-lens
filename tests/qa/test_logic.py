from itertools import product

import pytest

from ufleba_lens.qa.logic import combine, parse_expression

VALUES = ("contradicted", "unknown", "supported")


@pytest.mark.parametrize("a,b", list(product(VALUES, repeat=2)))
def test_kleene_conjunction_and_disjunction_truth_tables(a, b):
    assert combine("and", [a, b]) == VALUES[min(VALUES.index(a), VALUES.index(b))]
    assert combine("or", [a, b]) == VALUES[max(VALUES.index(a), VALUES.index(b))]


@pytest.mark.parametrize(
    "value,expected", list(zip(VALUES, reversed(VALUES), strict=False))
)
def test_negation_preserves_unknown(value, expected):
    assert combine("not", [value]) == expected


def test_operator_precedence_and_parentheses():
    tree = parse_expression("ა ან ბ და გ")
    assert tree.op == "or" and tree.children[1].op == "and"
    grouped = parse_expression("(ა ან ბ) და გ")
    assert grouped.op == "and" and grouped.children[0].op == "or"
    assert parse_expression("არა (ა და ბ)").op == "not"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ა და",
        "და ა",
        "ა ან ან ბ",
        "(ა",
        "ა)",
        "არა ა",
        "()",
        "(" * 10 + "ა" + ")" * 10,
    ],
)
def test_malformed_or_overly_nested_logic_is_rejected(text):
    with pytest.raises(ValueError):
        parse_expression(text)
