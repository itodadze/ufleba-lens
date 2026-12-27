"""Recognize digit quantities with common currencies and time units, not scope."""

import re
from collections import Counter
from decimal import Decimal

_UNITS = {
    "calendar_day": r"calendar\s+days?|კალენდარული\s+დღ(?:ე|ეს|ის|ისა|ეში|ემდე|ით)",
    "day": r"days?|დღ(?:ე|ეს|ის|ისა|ეში|ემდე|ით)",
    "month": r"months?|თვ(?:ე|ეს|ის|ისა|ეში|ემდე|ით)",
    "year": r"years?|წ(?:ელი|ელს|ლის|ლისა|ლით|ელიწადი|ელიწადს|ელიწადში)",
    "GEL": r"gel|lari|ლარ(?:ი|ს|ის|ისა|ით|ად)?",
    "EUR": r"eur|euros?|€|ევრო(?:ს|სი|ში)?",
    "USD": r"usd|(?:us\s+)?dollars?|\$|დოლარ(?:ი|ს|ის|ით|ად)?",
    "INR": r"inr|rupees?|₹|რუპი(?:ა|ის|ას)?",
    "percent": r"%|percent|per\s+cent|პროცენტ(?:ი|ს|ის|ით|მა)?",
}
_NUM = r"-?\d+(?:[.,]\d+)?"
_SCALE = r"(?:(?P<scale>thousand|million|billion|ათასი|ათას|მლნ\.?|მილიონი|მილიონ|მილიარდი|მილიარდ)\s*)?"
_FACTORS = {
    "thousand": 1000,
    "ათასი": 1000,
    "ათას": 1000,
    "million": 1000000,
    "მლნ": 1000000,
    "მილიონი": 1000000,
    "მილიონ": 1000000,
    "billion": 1000000000,
    "მილიარდი": 1000000000,
    "მილიარდ": 1000000000,
}
_PATTERNS = [
    (
        unit,
        re.compile(
            rf"(?<!\w)(?P<number>{_NUM})\s*{_SCALE}(?:{pattern})(?!\w)", re.IGNORECASE
        ),
    )
    for unit, pattern in _UNITS.items()
]
_PREFIXES = [
    (
        unit,
        re.compile(
            rf"(?<!\w)(?:{pattern})\s*(?P<number>{_NUM})(?!\d)\s*{_SCALE}",
            re.IGNORECASE,
        ),
    )
    for unit, pattern in {
        "GEL": "GEL",
        "EUR": r"EUR|€",
        "USD": r"USD|\$",
        "INR": r"INR|₹",
    }.items()
]


def quantities(text):
    values, occupied = Counter(), []
    for unit, pattern in _PATTERNS + _PREFIXES:
        for match in pattern.finditer(text):
            # A calendar-day mention also contains a day substring; count once.
            if any(
                match.start() < end and match.end() > start for start, end in occupied
            ):
                continue
            scale = (match["scale"] or "").lower().rstrip(".")
            amount = Decimal(match["number"].replace(",", ".")) * _FACTORS.get(scale, 1)
            value = format(amount.normalize(), "f")
            values[f"{value} {unit}"] += 1
            occupied.append(match.span())
    return values


def compare(source, target):
    a, b = quantities(source), quantities(target)
    return {
        "status": "not_applicable"
        if not a and not b
        else "matched"
        if a == b
        else "mismatch",
        "source": dict(a),
        "target": dict(b),
        "note": "Recognized digit quantities with time/currency units only. Written numbers, other units, comparisons and deadline scope still require review; matching is not proof of numerical meaning.",
    }
