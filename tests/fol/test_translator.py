from itertools import product

import pytest

from tests import PROJECT_ROOT
from tests.fol.interpretation import holds
from ufleba_lens.fol.examples import load_examples
from ufleba_lens.fol.translator import translate


@pytest.mark.parametrize("example", load_examples(PROJECT_ROOT), ids=lambda e: e.id)
def test_five_examples_match_reviewed_formulas_and_have_closed_scope(example):
    result = translate(example.text)
    assert result.status == "supported"
    assert result.syntax.construction == example.construction
    assert result.formula.render(ascii=True) == example.expected_ascii
    assert result.formula.validate() is result.formula
    payload = result.to_dict()
    assert payload["formula"] and payload["syntax"]["productions"]
    for phrase in (
        result.syntax.subject,
        result.syntax.predicate,
        result.syntax.condition,
    ):
        if phrase:
            assert 0 <= phrase.start < phrase.end <= len(example.text)
            assert example.text[phrase.start : phrase.end].strip()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ყველა ნივთი უნაკლოა.", "forall x. (Item(x) -> DefectFree(x))"),
        (
            "ყველა არაზუსტი პერსონალური მონაცემი მცდარია.",
            "forall x. ((Datum(x) & Inaccurate(x) & Personal(x)) -> Incorrect(x))",
        ),
        ("არსებობს ნაკლიანი საქონელი.", "exists x. (Goods(x) & Defective(x))"),
        ("არ არსებობს დაზიანებული ნივთი.", "not (exists x. (Item(x) & Damaged(x)))"),
        ("არცერთი მცდარი მონაცემი არ არის ზუსტი.", None),
        ("ყველა ნივთი არის ნაკლიანი.", "forall x. (Item(x) -> Defective(x))"),
        (
            "მოვაჭრე ვალდებულია პერსონალური მონაცემები დაიცვას.",
            "forall x. (Trader(x) -> ObligedTo(x, protect_personal_data))",
        ),
        (
            "ყველა მოვაჭრე ვალდებული არის დაიცვას პერსონალური მონაცემები.",
            "forall x. (Trader(x) -> ObligedTo(x, protect_personal_data))",
        ),
    ],
)
def test_new_lexical_combinations_and_copula_forms_need_no_example_id(text, expected):
    result = translate(text)
    if expected is None:
        assert result.status == "unsupported" and result.formula is None
    else:
        assert result.status == "supported"
        assert result.formula.render(ascii=True) == expected


def test_trailing_and_initial_condition_have_the_same_direction():
    a = translate("ნივთი ნივთობრივად უნაკლოა, თუ იგი შეთანხმებული ხარისხისაა.")
    b = translate("თუ ნივთი შეთანხმებული ხარისხისაა, მაშინ იგი ნივთობრივად უნაკლოა.")
    assert a.formula == b.formula and a.formula is not None
    # A thing can be defect-free without satisfying this sufficient condition.
    model = {"Item": {("a",)}, "AgreedQuality": set(), "MateriallyDefectFree": {("a",)}}
    assert holds(a.formula, ("a",), model)
    model["AgreedQuality"] = {("a",)}
    model["MateriallyDefectFree"] = set()
    assert not holds(a.formula, ("a",), model)


def test_negative_condition_preserves_its_scope():
    result = translate("ნივთი ნაკლიანია, თუ იგი არ არის უნაკლო.")
    assert (
        result.formula.render(ascii=True)
        == "forall x. ((Item(x) & not (DefectFree(x))) -> Defective(x))"
    )


def test_universal_does_not_assert_existence_but_existential_does():
    universal = translate("ყველა დაზიანებული ნივთი ნაკლიანია.").formula
    existential = translate("არსებობს დაზიანებული ნივთი.").formula
    model = {"Item": set(), "Damaged": set(), "Defective": set()}
    assert holds(universal, ("a",), model)
    assert not holds(existential, ("a",), model)


def test_quantifier_formulas_match_independent_conditions_in_all_two_object_models():
    texts = [
        "ყველა დაზიანებული ნივთი ნაკლიანია.",
        "არსებობს დაზიანებული ნივთი.",
        "არცერთი დაზიანებული ნივთი არ არის უნაკლო.",
    ]
    formulas = [translate(t).formula for t in texts]
    domain = ("a", "b")
    # Exhaust all assignments to Item, Damaged, Defective and DefectFree.
    for bits in product((False, True), repeat=8):
        relations = {
            name: {
                (v,)
                for v, flag in zip(domain, bits[2 * i : 2 * i + 2], strict=False)
                if flag
            }
            for i, name in enumerate(("Item", "Damaged", "Defective", "DefectFree"))
        }
        items = {v[0] for v in relations["Item"]}
        damaged = {v[0] for v in relations["Damaged"]}
        defective = {v[0] for v in relations["Defective"]}
        free = {v[0] for v in relations["DefectFree"]}
        expected = [
            items & damaged <= defective,
            bool(items & damaged),
            not bool(items & damaged & free),
        ]
        assert [holds(f, domain, relations) for f in formulas] == expected


def test_negative_concord_is_not_a_double_negation_or_not_every():
    formula = translate("არცერთი დაზიანებული ნივთი არ არის უნაკლო.").formula
    model = {
        "Item": {("a",), ("b",)},
        "Damaged": {("a",), ("b",)},
        "DefectFree": {("a",)},
    }
    assert not holds(formula, ("a", "b"), model)


def test_obligation_does_not_assert_performance():
    result = translate(load_examples(PROJECT_ROOT)[4].text)
    model = {
        "ECommerceParty": {("alice",)},
        "ObligedTo": {("alice", "protection_action")},
    }
    assert holds(
        result.formula,
        ("alice", "protection_action"),
        model,
        {"protect_personal_data": "protection_action"},
    )
    assert "Protects(" not in result.formula.render()
    assert any("does not assert execution" in note for note in result.notes)


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "ყველა.",
        "არსებობს.",
        "არცერთი ნივთი უნაკლოა.",
        "ყველა უცნობი ნივთი ნაკლიანია.",
        "ყველა ნივთმა ნაკლიანია.",
        "ყველა დაზიანებული ნივთი ნაკლიანია და ყველა მოვაჭრე მომხმარებელია.",
        "ნივთი ნაკლიანია.",
        "ნივთი უნაკლოა, მხოლოდ თუ იგი შეთანხმებული ხარისხისაა.",
        "ნივთი უნაკლოა, თუ საქონელი შეთანხმებული ხარისხისაა.",
        "მოვაჭრე არ არის ვალდებული დაიცვას პერსონალური მონაცემები.",
        "მოვაჭრე ვალდებულია არ დაიცვას პერსონალური მონაცემები.",
        "ყველა ნივთი ნაკლიანია?",
        "ნივთი ნაკლიანია. არსებობს საქონელი.",
        "ყველა მოვაჭრე ვალდებულია დაიცვას მონაცემები.",
    ],
)
def test_unsupported_scope_unknown_words_and_extra_clauses_never_produce_a_formula(
    text,
):
    result = translate(text)
    assert result.status == "unsupported"
    assert result.formula is None and result.syntax is None
    assert result.to_dict()["ascii"] is None and result.notes


def test_runtime_converter_does_not_read_examples_corpus_or_gold_formulas(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Runtime translation must not load reference examples")

    monkeypatch.setattr("ufleba_lens.fol.examples.load_corpus", forbidden)
    monkeypatch.setattr("ufleba_lens.fol.examples.load_examples", forbidden)
    assert translate("ყველა ნაკლიანი საქონელი დაზიანებულია.").status == "supported"


def test_input_limits_and_types_are_explicit():
    with pytest.raises(TypeError):
        translate(None)
    assert translate("ა" * 1001).status == "unsupported"
    assert translate("ნივთი " * 61).status == "unsupported"


def test_universal_negation_scope_is_not_guessed():
    result = translate("ყველა დაზიანებული ნივთი არ არის უნაკლო.")
    assert result.status == "ambiguous" and result.formula is None
    assert "not all vs all not" in result.notes[0]
