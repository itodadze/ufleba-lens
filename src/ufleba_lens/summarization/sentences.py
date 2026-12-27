"""Conservative sentence boundaries with exact offsets into the quotation."""

import re
from dataclasses import dataclass

_ENDING = re.compile(r"""[.!?…]+[»”’“"')\]]*(?=\s|$)""")
_LAST_WORD = re.compile(r"[^\W\d_]+(?:\.[^\W\d_]+)*$", re.UNICODE)
_ABBREVIATIONS = {"მაგ", "იხ", "ე.ი", "ე.წ", "ა.შ", "ქ", "გვ", "პროფ", "დრ", "მუხ"}


@dataclass(frozen=True)
class SentenceSpan:
    text: str
    start: int
    end: int


def sentence_spans(text: str) -> tuple[SentenceSpan, ...]:
    """Split at final punctuation, preserving decimals and common abbreviations.

    This is a small boundary heuristic for the curated prose, not a general
    Georgian sentence segmenter. Ambiguous abbreviations may merge sentences.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    spans, start = [], 0

    def append(end):
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            spans.append(SentenceSpan(text[left:right], left, right))

    for match in _ENDING.finditer(text):
        word = _LAST_WORD.search(text[: match.start()])
        if (
            match.group() == "."
            and word
            and (word[0].casefold() in _ABBREVIATIONS or len(word[0]) == 1)
        ):
            continue
        append(match.end())
        start = match.end()
    append(len(text))
    return tuple(spans)
