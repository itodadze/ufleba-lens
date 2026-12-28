import pytest

from tests import PROJECT_ROOT
from ufleba_lens.translation.datasets import load_checks, slot_matches
from ufleba_lens.translation.transfer.translator import parse, translate

BOOK = load_checks(PROJECT_ROOT)
PAIRS = [*BOOK["development"], *BOOK["generalization"]]


@pytest.mark.parametrize("case", PAIRS, ids=lambda c: c["id"])
@pytest.mark.parametrize("source,target", [("ka", "en"), ("en", "ka")])
def test_reference_pairs_preserve_expected_slots_in_both_directions(
    case, source, target
):
    result = translate(case[source], source, target)
    assert result.status == "supported", result.reason
    assert result.text and slot_matches(result.meaning, case["expected"])
    assert parse(case[target], target) == result.meaning
    returned = translate(result.text, target, source)
    assert returned.status == "supported" and returned.meaning == result.meaning
    assert result.to_dict()["target_meaning_checked"]


@pytest.mark.parametrize("case", BOOK["rejections"], ids=lambda c: c["id"])
def test_unresolved_or_unsupported_input_never_produces_a_partial_translation(case):
    source = case["language"]
    result = translate(case["text"], source, "en" if source == "ka" else "ka")
    assert result.status == case["status"]
    assert result.text is None and result.meaning is None and result.reason
    assert not result.to_dict()["target_meaning_checked"]


@pytest.mark.parametrize(
    "ka,en,mode",
    [
        (
            "მოვაჭრე ვალდებულია მომხმარებელს თანხა დაუბრუნოს.",
            "The trader must return the money to the consumer.",
            "required",
        ),
        (
            "მოვაჭრე არ არის ვალდებული მომხმარებელს თანხა დაუბრუნოს.",
            "The trader is not required to return the money to the consumer.",
            "not_required",
        ),
        (
            "მოვაჭრეს ეკრძალება მომხმარებელს თანხა დაუბრუნოს.",
            "The trader must not return the money to the consumer.",
            "forbidden",
        ),
        (
            "მოვაჭრეს უფლება აქვს თანხა მოითხოვოს.",
            "The trader may request the money.",
            "permitted",
        ),
        (
            "მოვაჭრეს არ აქვს უფლება თანხა მოითხოვოს.",
            "The trader is not permitted to request the money.",
            "not_permitted",
        ),
    ],
)
def test_modal_minimal_pairs_do_not_collapse_permission_denial_and_no_obligation(
    ka, en, mode
):
    assert parse(ka, "ka").modality == parse(en, "en").modality == mode


@pytest.mark.parametrize("value", [1, 7, 14, 21, 45, 365])
def test_unseen_deadline_values_and_singular_plural_units_are_generated(value):
    text = f"მომხმარებელი ვალდებულია გამყიდველს დაზიანებული ნივთი {value} დღის განმავლობაში დაუბრუნოს."
    result = translate(text)
    assert result.status == "supported"
    assert result.meaning.deadline.value == value
    assert f"within {value} {'day' if value == 1 else 'days'}" in result.text
    assert result.meaning.subject.concept == "Consumer"
    assert result.meaning.recipient.concept == "Seller"
    assert result.meaning.patient.modifiers == ("Damaged",)


def test_case_roles_survive_georgian_argument_reordering():
    a = parse("მოვაჭრე ვალდებულია მომხმარებელს დაზიანებული ნივთი მიაწოდოს.", "ka")
    b = parse("მოვაჭრე ვალდებულია დაზიანებული ნივთი მომხმარებელს მიაწოდოს.", "ka")
    c = parse("მოვაჭრე ვალდებულია მიაწოდოს მომხმარებელს დაზიანებული ნივთი.", "ka")
    assert a == b == c
    assert a.subject.concept == "Trader" and a.recipient.concept == "Consumer"


def test_ergative_must_frame_has_the_same_actor_as_the_obligation_frame():
    a = parse("მოვაჭრემ უნდა მომხმარებელს საქონელი მიაწოდოს.", "ka")
    b = parse("მოვაჭრე ვალდებულია მომხმარებელს საქონელი მიაწოდოს.", "ka")
    assert a == b


def test_condition_direction_and_negation_are_not_reversed():
    result = translate("ნივთი ნაკლიანია, თუ იგი არ არის უნაკლო.")
    assert result.meaning.condition.property.concept == "DefectFree"
    assert result.meaning.condition.property.negative
    assert result.meaning.consequent.property.concept == "Defective"
    assert not result.meaning.consequent.property.negative
    assert result.text == "If the item is not defect-free, it is defective."


def test_deadline_exception_does_not_cancel_delivery_or_without_delay_manner():
    case = next(c for c in PAIRS if c["id"] == "D07")
    result = translate(case["ka"])
    assert result.status == "supported"
    assert (
        result.meaning.modality == "required"
        and result.meaning.manner == "without_delay"
    )
    assert result.meaning.deadline.contract_condition is False
    assert (
        "; unless the contract provides otherwise, the deadline is 30 calendar days"
        in result.text
    )
    opposite = translate(
        case["ka"].replace("არ არის გათვალისწინებული", "არის გათვალისწინებული")
    )
    assert (
        opposite.status == "supported"
        and opposite.meaning.deadline.contract_condition is True
    )
    assert "; if the contract provides otherwise" in opposite.text


def test_target_self_check_blocks_a_renderer_that_changes_modality(monkeypatch):
    monkeypatch.setattr(
        "ufleba_lens.translation.transfer.translator.generate",
        lambda meaning, lang: "The trader may deliver the goods to the consumer.",
    )
    result = translate("მოვაჭრე ვალდებულია მომხმარებელს საქონელი მიაწოდოს.")
    assert result.status == "unsupported" and result.text is None
    assert "semantic fields" in result.reason


def test_numbers_are_not_invented_when_input_has_no_deadline():
    result = translate("მოვაჭრე ვალდებულია მომხმარებელს თანხა დაუბრუნოს.")
    assert result.status == "supported" and result.meaning.deadline is None
    assert not any(c.isdecimal() for c in result.text)


def test_runtime_does_not_read_reference_pairs_or_corpus(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "Runtime translation must use rules, not a lookup of reference sentences"
        )

    monkeypatch.setattr("ufleba_lens.translation.datasets.load_checks", forbidden)
    monkeypatch.setattr("ufleba_lens.translation.datasets.load_corpus", forbidden)
    result = translate(
        "გამყიდველი ვალდებულია მყიდველს ნივთი 9 თვის განმავლობაში დაუბრუნოს."
    )
    assert result.status == "supported" and result.meaning.deadline.value == 9


def test_case_and_whitespace_normalization_do_not_change_meaning():
    text = "მოვაჭრე ვალდებულია მომხმარებელს თანხა დაუბრუნოს."
    assert translate(text).meaning == translate(text.upper().replace(" ", "  ")).meaning


def test_direction_limits_and_invalid_types_are_explicit():
    with pytest.raises(TypeError):
        translate(None)
    with pytest.raises(ValueError):
        translate("Text", "ka", "ka")
    with pytest.raises(ValueError):
        translate("Text", "en", "fr")
    assert translate("").status == "unsupported"
    assert translate("ა" * 1501).status == "unsupported"


def test_action_sense_guards_do_not_turn_money_into_consent():
    source = parse("მომხმარებელს უფლება აქვს თანხმობა გამოიხმოს.", "ka")
    assert source.action == "withdraw_consent" and source.patient.concept == "Consent"
    result = translate("მომხმარებელს უფლება აქვს თანხა გამოიხმოს.")
    assert result.status == "unsupported"


@pytest.mark.parametrize(
    "text",
    ["There are a damaged items.", "There is an trader.", "There is damaged item."],
)
def test_existential_article_errors_are_not_silently_normalized(text):
    assert translate(text, "en", "ka").status == "unsupported"


def test_mass_and_plural_existentials_remain_supported():
    assert translate("There is some money.", "en", "ka").status == "supported"
    assert (
        translate("There are some inaccurate data.", "en", "ka").status == "supported"
    )
