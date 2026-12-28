"""Conservative diagnostics: a warning is evidence, silence is not a guarantee."""

import re
from collections import Counter
from decimal import Decimal

from ufleba_lens.translation.quantities import compare as compare_quantities
from ufleba_lens.translation.transfer.models import Unsupported
from ufleba_lens.translation.transfer.translator import parse

_NUMBER = re.compile(r"(?<!\w)-?\d+(?:[.,]\d+)?(?:\s*%)?")


def numbers(text):
    # Decimal comma/dot variants are equivalent; percentages remain distinct.
    values = []
    for match in _NUMBER.finditer(text):
        form = "".join(match.group().split())
        percent = form.endswith("%")
        value = format(Decimal(form.rstrip("%").replace(",", ".")).normalize(), "f")
        values.append(value + ("%" if percent else ""))
    return Counter(values)


def _differences(left, right, path=""):
    result = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            result.extend(
                _differences(left.get(key), right.get(key), f"{path}.{key}".lstrip("."))
            )
    elif left != right:
        result.append(path)
    return result


def check_translation(source_text, target_text, source="ka", target="en"):
    quantity_units = compare_quantities(source_text, target_text)
    original, translated = numbers(source_text), numbers(target_text)
    numeric = {
        "status": "not_applicable"
        if not original and not translated
        else "matched"
        if original == translated
        else "mismatch",
        "source": dict(original),
        "target": dict(translated),
        "note": "Digit quantities only; written-out numbers, units and deadline scope require review.",
    }
    meanings = []
    for text, language in ((source_text, source), (target_text, target)):
        try:
            meanings.append(parse(text, language))
        except Unsupported:
            meanings.append(None)
    a, b = meanings
    semantic = {
        "status": "unavailable",
        "differences": [],
        "source_parsed": a is not None,
        "target_parsed": b is not None,
        "note": "Full meaning comparison requires both sentences to fit the controlled grammar. Unavailable is not passed.",
    }
    if a is not None and b is not None:
        semantic["differences"] = _differences(a.to_dict(), b.to_dict())
        semantic["status"] = "matched" if a == b else "mismatch"
    warnings = []
    if numeric["status"] == "mismatch":
        warnings.append(
            "Digit quantities changed or disappeared; check the translation against the source."
        )
    if quantity_units["status"] == "mismatch":
        warnings.append(
            "Recognized quantity/unit expressions differ; check currencies, time units and numbers written as words."
        )
    if semantic["status"] == "mismatch":
        warnings.append(
            "Represented meaning changed: " + ", ".join(semantic["differences"])
        )
    if semantic["status"] == "unavailable":
        warnings.append(
            "Roles, negation, obligations, units and conditions have not been automatically verified for this wording."
        )
    return {
        "numbers": numeric,
        "quantities": quantity_units,
        "meaning": semantic,
        "warnings": warnings,
    }
