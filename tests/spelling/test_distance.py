"""Compare optimized Levenshtein against independent dynamic programming."""

import itertools
import random

import pytest

from ufleba_lens.spelling.distance import CandidateIndex, levenshtein


def oracle(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        new = [i]
        for j, b in enumerate(right, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("", "ნივთი", 5),
        ("ნივთი", "ნივთი", 0),
        ("ნივთი", "ნითვი", 2),
        ("მომხმარებლი", "მომხმარებელი", 1),
        ("აბგ" * 35, "აბგ" * 35 + "ა", 1),
    ],
)
def test_unit_cost_unicode_distance(left, right, expected):
    assert levenshtein(left, right) == expected
    assert levenshtein(right, left) == expected


def test_random_distance_matches_independent_dp():
    rng = random.Random(27)
    words = ["".join(rng.choices("აბგდე", k=rng.randrange(15))) for _ in range(100)]
    for left, right in zip(words, reversed(words), strict=True):
        assert levenshtein(left, right) == oracle(left, right)


def test_metric_search_is_exhaustive_within_radius_and_cache_round_trips(tmp_path):
    words = {
        "".join(w)
        for length in (1, 2, 3)
        for w in itertools.product("აბგ", repeat=length)
    }
    tree = CandidateIndex(words)
    path = tmp_path / "tree.json.gz"
    tree.save(path)
    loaded = CandidateIndex.load(path)
    for query in ("ა", "აბგ", "დბ", "", "გაბგ"):
        expected = {(w, oracle(query, w)) for w in words if oracle(query, w) <= 2}
        assert set(tree.search(query, 2)) == expected
        assert loaded.search(query, 2) == tree.search(query, 2)


def test_bad_radius_rejected():
    with pytest.raises(ValueError):
        CandidateIndex(["ნივთი"]).search("ნითვი", -1)
