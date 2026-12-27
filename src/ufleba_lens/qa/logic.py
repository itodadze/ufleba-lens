"""Three-valued logic for short statements joined by და / ან / არა (...).

AND binds more tightly than OR. Unknown does not mean false. Individual atoms
are interpreted by the bounded domain grammar; negation is never guessed from
a bag of words. This syntax deliberately does not support arbitrary prose.
"""

import re
from dataclasses import dataclass

from ufleba_lens.qa.language import validate_text

_TOKENS = re.compile(r"\(|\)|\bდა\b|\bან\b|\bარა\b")


@dataclass(frozen=True)
class Expression:
    op: str
    text: str = ""
    children: tuple["Expression", ...] = ()


def combine(op, values):
    values = tuple(values)
    if op == "not":
        return {
            "supported": "contradicted",
            "contradicted": "supported",
            "unknown": "unknown",
        }[values[0]]
    if op == "and":
        return (
            "contradicted"
            if "contradicted" in values
            else "unknown"
            if "unknown" in values
            else "supported"
        )
    if op == "or":
        return (
            "supported"
            if "supported" in values
            else "unknown"
            if "unknown" in values
            else "contradicted"
        )
    raise ValueError("Unknown logical operator")


def parse_expression(text):
    text = validate_text(text).rstrip(".?! ")
    parts, start = [], 0
    for match in _TOKENS.finditer(text):
        if text[start : match.start()].strip():
            parts.append(text[start : match.start()].strip())
        parts.append(match[0])
        start = match.end()
    if text[start:].strip():
        parts.append(text[start:].strip())
    if not parts or len(parts) > 63:
        raise ValueError("Use a short nonempty statement")
    position = 0

    def primary(depth):
        nonlocal position
        if depth > 8 or position >= len(parts):
            raise ValueError("Incomplete or overly nested expression")
        token = parts[position]
        position += 1
        if token == "არა":
            if position >= len(parts) or parts[position] != "(":
                raise ValueError("Group negation uses არა (...)")
            return Expression("not", children=(primary(depth + 1),))
        if token == "(":
            result = disjunction(depth + 1)
            if position >= len(parts) or parts[position] != ")":
                raise ValueError("Unbalanced parentheses")
            position += 1
            return result
        if token in {"და", "ან", ")"}:
            raise ValueError("Missing statement")
        return Expression("atom", token)

    def conjunction(depth):
        nonlocal position
        result = primary(depth)
        while position < len(parts) and parts[position] == "და":
            position += 1
            result = Expression("and", children=(result, primary(depth)))
        return result

    def disjunction(depth):
        nonlocal position
        result = conjunction(depth)
        while position < len(parts) and parts[position] == "ან":
            position += 1
            result = Expression("or", children=(result, conjunction(depth)))
        return result

    expression = disjunction(0)
    if position != len(parts):
        raise ValueError("Unexpected text after expression")
    return expression
