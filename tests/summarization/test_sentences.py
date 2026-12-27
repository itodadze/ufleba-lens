from itertools import pairwise

import pytest

from ufleba_lens.summarization.sentences import sentence_spans


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", []),
        (" \n ", []),
        ("ერთი წინადადება", ["ერთი წინადადება"]),
        ("  პირველი.\n მეორე! მესამე?  ", ["პირველი.", "მეორე!", "მესამე?"]),
        ("ფასი 2.50 ლარია. ვადა 14 დღეა.", ["ფასი 2.50 ლარია.", "ვადა 14 დღეა."]),
        (
            "მაგ. თანხა დაბრუნდება. ვადა გადის.",
            ["მაგ. თანხა დაბრუნდება.", "ვადა გადის."],
        ),
        ("ეს ე.ი. თანხმობაა. ვადა გადის.", ["ეს ე.ი. თანხმობაა.", "ვადა გადის."]),
        ("„თანხმობა გაუქმდა.“ შემდეგი წესი.", ["„თანხმობა გაუქმდა.“", "შემდეგი წესი."]),
        ("წესი… გამონაკლისი!", ["წესი…", "გამონაკლისი!"]),
    ],
)
def test_boundaries_keep_original_offsets_and_complete_punctuation(text, expected):
    spans = sentence_spans(text)
    assert [s.text for s in spans] == expected
    assert all(text[s.start : s.end] == s.text for s in spans)
    assert all(a.end <= b.start for a, b in pairwise(spans))


def test_nontext_is_rejected():
    with pytest.raises(TypeError, match="string"):
        sentence_spans(None)
