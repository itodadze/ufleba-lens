"""Greedy query coverage and marginal relevance over atomic passage groups."""

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Group:
    index: int
    sentence_ids: frozenset[int]
    terms: tuple[str, ...]
    centrality: float


@dataclass(frozen=True)
class Selection:
    indices: tuple[int, ...]
    omitted_indices: tuple[int, ...]
    uncovered_terms: tuple[str, ...]
    review_indices: tuple[int, ...] = ()


def _similarities(groups):
    vocabulary = sorted({term for g in groups for term in g.terms})
    columns = {term: i for i, term in enumerate(vocabulary)}
    counts = np.zeros((len(groups), len(vocabulary)), dtype=np.float64)
    for row, group in enumerate(groups):
        for term, count in Counter(group.terms).items():
            counts[row, columns[term]] = 1 + np.log(count)
    idf = np.log((1 + len(groups)) / (1 + (counts > 0).sum(axis=0))) + 1
    vectors = counts * idf
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return np.clip(vectors @ vectors.T, 0, 1), dict(zip(vocabulary, idf, strict=True))


def select_groups(groups, query_terms, target):
    """Prefer new query terms per sentence, then MMR and TextRank centrality.

    The first group keeps the original maximum-overlap preference. If it covers
    the entire query, no lower-overlap group is added just to fill the target.
    Otherwise, candidates need at least half its query overlap. After query gains
    are exhausted, related groups may contribute new information: TF-IDF cosine
    to the seed must be >= .2. MMR uses .7 relevance + .3 non-redundancy.
    These fixed heuristics are not semantic completeness or relevance proofs.

    Only the first atomic group may exceed the target. Subsequent groups must
    fit the remaining space. Identical sentence IDs consume space only once.
    """
    groups = tuple(g for g in groups if g.sentence_ids)
    if not groups:
        return Selection((), (), ())
    similarities, weights = _similarities(groups)
    matches = [set(g.terms) & query_terms for g in groups]
    coverage = [len(m) / len(query_terms) if query_terms else 0 for m in matches]
    focused = any(matches)
    first = max(
        range(len(groups)),
        key=lambda i: (coverage[i], groups[i].centrality, -groups[i].index),
    )
    selected = [first]
    seen = set(groups[first].sentence_ids)
    covered = set(matches[first])
    initially_complete = focused and covered >= query_terms

    def eligible(i):
        if i in selected or not groups[i].sentence_ids - seen:
            return False
        if not focused:
            return True
        if initially_complete or coverage[i] < coverage[first] * 0.5:
            return False
        return bool(matches[i] - covered) or similarities[first, i] >= 0.2

    def priority(i):
        if not focused:
            return (0, 0, groups[i].centrality, -groups[i].index)
        cost = len(groups[i].sentence_ids - seen)
        gain = sum(weights[t] for t in sorted(matches[i] - covered)) / cost
        redundancy = max(similarities[i, j] for j in selected)
        mmr = 0.7 * coverage[i] + 0.3 * (1 - redundancy)
        return (gain, mmr, groups[i].centrality, -groups[i].index)

    while len(seen) < target:
        options = [
            i
            for i in range(len(groups))
            if eligible(i) and len(seen | groups[i].sentence_ids) <= target
        ]
        if not options:
            break
        chosen = max(options, key=priority)
        selected.append(chosen)
        seen.update(groups[chosen].sentence_ids)
        covered.update(matches[chosen])
    return Selection(
        tuple(sorted(groups[i].index for i in selected)),
        tuple(groups[i].index for i in range(len(groups)) if eligible(i)),
        tuple(sorted(query_terms - covered)) if focused else (),
        tuple(
            g.index
            for i, g in enumerate(groups)
            if focused
            and not initially_complete
            and i not in selected
            and g.sentence_ids - seen
            and matches[i]
            and not eligible(i)
        ),
    )
