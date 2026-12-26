"""Exact Levenshtein distance and a metric-tree candidate index; no edit tables."""

import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def levenshtein(left: str, right: str) -> int:
    """Unit-cost insertion/deletion/substitution using Myers' bit-vector DP.

    Transposition is two edits. Python integers support words longer than 64 bits.
    """
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) > len(right):
        left, right = right, left
    masks = {}
    for i, letter in enumerate(left):
        masks[letter] = masks.get(letter, 0) | (1 << i)
    positive, negative, score = ~0, 0, len(left)
    top = 1 << (len(left) - 1)
    for letter in right:
        equal = masks.get(letter, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & top) - bool(minus & top)
        plus = (plus << 1) | 1
        minus <<= 1
        positive = minus | ~(vertical | plus)
        negative = plus & vertical
    return score


class CandidateIndex:
    """BK-tree exact radius search; construction order is deterministic."""

    def __init__(self, words=()):
        self.words = frozenset(words)
        self.nodes = []
        for word in sorted(self.words, key=lambda w: (len(w), w)):
            if not self.nodes:
                self.nodes.append((word, {}))
                continue
            index = 0
            while True:
                current, children = self.nodes[index]
                distance = levenshtein(word, current)
                if distance not in children:
                    children[distance] = len(self.nodes)
                    self.nodes.append((word, {}))
                    break
                index = children[distance]

    def search(self, word, max_distance=2):
        if type(max_distance) is not int or max_distance < 0:
            raise ValueError("max_distance must be a nonnegative integer")
        result, pending = [], [0] if self.nodes else []
        while pending:
            value, children = self.nodes[pending.pop()]
            distance = levenshtein(word, value)
            if distance <= max_distance:
                result.append((value, distance))
            pending.extend(
                child
                for edge, child in children.items()
                if distance - max_distance <= edge <= distance + max_distance
            )
        return tuple(sorted(result, key=lambda item: (item[1], item[0])))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=path.parent, suffix=".tmp", delete=False
        ) as temporary:
            staging = Path(temporary.name)
        try:
            with gzip.open(staging, "wt", encoding="utf-8") as stream:
                json.dump(self.nodes, stream, ensure_ascii=False, separators=(",", ":"))
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = json.load(stream)
        if not isinstance(rows, list):
            raise TypeError("Invalid candidate index")
        nodes = []
        for index, row in enumerate(rows):
            if (
                not isinstance(row, list)
                or len(row) != 2
                or not isinstance(row[0], str)
                or not isinstance(row[1], dict)
            ):
                raise ValueError("Invalid candidate node")
            children = {int(distance): child for distance, child in row[1].items()}
            if any(
                distance < 1 or type(child) is not int or not index < child < len(rows)
                for distance, child in children.items()
            ):
                raise ValueError("Invalid candidate edge")
            nodes.append((row[0], children))
        result = cls()
        result.nodes = nodes
        result.words = frozenset(word for word, _ in nodes)
        if len(result.words) != len(nodes):
            raise ValueError("Duplicate indexed words")
        return result
