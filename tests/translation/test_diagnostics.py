import pytest

from ufleba_lens.translation.diagnostics import check_translation, numbers


@pytest.mark.parametrize(
    "a,b", [("37.4%", "37,4 %"), ("14 14", "14 14"), ("1000", "1000.0")]
)
def test_digit_normalization(a, b):
    assert numbers(a) == numbers(b)


@pytest.mark.parametrize(
    "a,b", [("14 14", "14"), ("-5", "5"), ("42%", "42"), ("30", "3")]
)
def test_quantity_changes_are_not_silently_equal(a, b):
    assert numbers(a) != numbers(b)


@pytest.mark.parametrize(
    "target,path",
    [
        ("The trader must not return the money to the consumer.", "modality"),
        ("The consumer must return the money to the trader.", "subject.concept"),
        ("The trader may return the money to the consumer.", "modality"),
        ("The trader must return the money to the consumer within 7 days.", "deadline"),
    ],
)
def test_meaning_checks_detect_critical_changes(target, path):
    check = check_translation(
        "მოვაჭრე ვალდებულია მომხმარებელს თანხა დაუბრუნოს.", target
    )
    assert check["meaning"]["status"] == "mismatch"
    assert path in check["meaning"]["differences"]


def test_no_parse_or_no_digits_does_not_establish_semantic_accuracy():
    check = check_translation("ამანათი დაიკარგა.", "The parcel arrived.")
    assert check["numbers"]["status"] == "not_applicable"
    assert check["meaning"]["status"] == "unavailable"
    assert check["warnings"]
