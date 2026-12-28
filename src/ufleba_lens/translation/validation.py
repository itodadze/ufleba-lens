"""Shared translation input limits and model-loading errors."""

import unicodedata


class ModelUnavailable(RuntimeError):
    """Optional dependencies or the prepared local checkpoint are missing."""


class TranslationInputError(ValueError):
    """Input cannot be translated without truncation or an invalid direction."""


def validate_input(text, source, target):
    if not isinstance(text, str):
        raise TypeError("Translation input must be a string")
    if {source, target} != {"ka", "en"}:
        raise ValueError("Choose Georgian → English or English → Georgian")
    text = unicodedata.normalize("NFC", text).strip()
    if not text or not any(c.isalpha() for c in text):
        raise TranslationInputError("Enter a sentence containing words")
    if len(text) > 1500:
        raise TranslationInputError("Use at most 1500 characters")
    return text
