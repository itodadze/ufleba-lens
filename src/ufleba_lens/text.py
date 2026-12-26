"""Shared offset-preserving tokenization and lookup normalization."""

import re
import unicodedata
from dataclasses import dataclass

_TOKEN = re.compile(
    r"\d+(?:[.,]\d+)*(?:[-–]\d+)?%?(?:-[ა-ჰ]+)?|[^\W\d_]+(?:[-’'][^\W\d_]+)*|[^\s]",
    re.UNICODE,
)


@dataclass(frozen=True)
class Token:
    form: str
    start: int
    end: int


def normalize(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold()


def tokenize(text: str) -> tuple[Token, ...]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return tuple(Token(m[0], m.start(), m.end()) for m in _TOKEN.finditer(text))


def quoted_token_indices(tokens):
    """Protect quoted/parenthesized spans, including punctuation and delimiters."""
    pairs = {'"': '"', "„": "“", "“": "”", "«": "»", "(": ")", "[": "]"}
    stack, indices = [], set()
    for i, token in enumerate(tokens):
        word = token.form
        if stack:
            indices.add(i)
        if stack and word == stack[-1]:
            stack.pop()
        elif word in pairs:
            indices.add(i)
            stack.append(pairs[word])
    return frozenset(indices)
