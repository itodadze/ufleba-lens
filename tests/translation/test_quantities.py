import pytest

from ufleba_lens.translation.quantities import compare, quantities


@pytest.mark.parametrize(
    "ka,en",
    [
        ("30 ლარს", "EUR 30"),
        ("14 დღის განმავლობაში", "within 14 months"),
        ("30 კალენდარული დღისა", "30 days"),
        ("14 days and 30 months", "30 days and 14 months"),
        ("597 მლნ ლარი", "₹597 million"),
        ("950 ლარი", "950 million lari"),
    ],
)
def test_units_and_quantity_associations_are_preserved(ka, en):
    assert compare(ka, en)["status"] == "mismatch"


@pytest.mark.parametrize(
    "ka,en",
    [
        ("30 ლარს", "30 lari"),
        ("30 ლარი", "GEL 30"),
        ("14 დღის განმავლობაში", "within 14 days"),
        ("30 კალენდარული დღისა", "30 calendar days"),
        ("6 თვის შემდეგ", "after 6 months"),
        ("2 წლის განმავლობაში", "within 2 years"),
        ("37.4 პროცენტმა", "37.4%"),
        ("42%", "42 percent"),
        ("597 მლნ ლარი", "597 million lari"),
        ("2 ათასი დოლარი", "$2000"),
    ],
)
def test_common_time_and_currency_forms_match(ka, en):
    assert compare(ka, en)["status"] == "matched"


def test_calendar_day_mentions_are_not_double_counted():
    assert quantities("30 calendar days and 14 days") == {
        "30 calendar_day": 1,
        "14 day": 1,
    }


def test_absent_quantity_units_are_not_claimed_as_verified():
    assert compare("ამანათი მოვიდა", "The parcel arrived")["status"] == "not_applicable"
