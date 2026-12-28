"""Query-focused TextRank over unchanged source sentences.

TF-IDF cosine builds the sentence graph for weighted PageRank. Query coverage
in sentences and editorial titles keeps selection on topic; TextRank orders
groups with the best coverage. Without query overlap it uses centrality alone.
Related sentences from the same passage are selected together, so a target is
soft rather than a truncation rule.
Only exact normalized repetitions are removed: similar rules may differ in a
negation, number or condition. Passage context always accompanies the output.
"""

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from ufleba_lens.retrieval.passages import Passage
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.summarization.sentences import sentence_spans
from ufleba_lens.text import normalize


@dataclass(frozen=True)
class SummarySentence:
    text: str
    passage_id: str
    start: int
    end: int
    score: float
    query_coverage: float


@dataclass(frozen=True)
class ExtractiveSummary:
    sentences: tuple[SummarySentence, ...]
    passages: tuple[Passage, ...]
    target_sentences: int
    candidate_sentences: int
    normalization: str
    method: str = "query_focused_textrank"

    @property
    def text(self):
        return " ".join(sentence.text for sentence in self.sentences)

    @property
    def status(self):
        return "summarized" if self.sentences else "insufficient_evidence"

    def to_dict(self):
        return {**asdict(self), "text": self.text, "status": self.status}


def _textrank(terms):
    """Weighted PageRank, including isolated sentences and dangling nodes."""
    vocabulary = sorted({term for sentence in terms for term in sentence})
    columns = {term: i for i, term in enumerate(vocabulary)}
    counts = np.zeros((len(terms), len(vocabulary)), dtype=np.float64)
    for row, sentence in enumerate(terms):
        for term, count in Counter(sentence).items():
            counts[row, columns[term]] = 1 + np.log(count)
    idf = np.log((1 + len(terms)) / (1 + (counts > 0).sum(axis=0))) + 1
    vectors = counts * idf
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    edges = np.clip(vectors @ vectors.T, 0, 1)
    np.fill_diagonal(edges, 0)
    totals = edges.sum(axis=1, keepdims=True)
    transitions = np.divide(edges, totals, out=np.zeros_like(edges), where=totals > 0)
    teleport = np.full(len(terms), 1 / len(terms))
    ranks = teleport.copy()
    dangling = totals[:, 0] == 0
    for _ in range(100):
        updated = 0.15 * teleport + 0.85 * (
            transitions.T @ ranks + ranks[dangling].sum() * teleport
        )
        if np.abs(updated - ranks).sum() < 1e-9:
            ranks = updated
            break
        ranks = updated
    return ranks


def summarize(passages, *, query="", target_sentences=3, tokenizer=None):
    """Summarize already retrieved evidence; never search or invent an answer.

    Passage order is retrieval order. Query coverage, then TextRank, select
    passage groups; output keeps that order and each group's original sentence
    order. A whole group may take the summary above its target. Lower-coverage
    passages are not added just to fill space. Empty input produces no summary.
    """
    if type(target_sentences) is not int or target_sentences < 1:
        raise ValueError("target_sentences must be a positive integer")
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    passages = tuple(passages)
    if any(not isinstance(p, Passage) for p in passages):
        raise TypeError("Expected source-linked Passage records")
    if len({p.id for p in passages}) != len(passages):
        raise ValueError("Passage IDs must be unique")
    tokenizer = tokenizer if tokenizer is not None else SearchTokenizer()
    groups, unique, terms = [], {}, []
    query_terms = set(tokenizer(query))
    for passage in passages:
        group = []
        for span in sentence_spans(passage.text):
            words = tokenizer(span.text)
            if not words:
                continue
            key = " ".join(normalize(span.text).split())
            if key not in unique:
                unique[key] = len(terms)
                terms.append(words)
            group.append((span, unique[key]))
        groups.append(group)
    if not terms:
        return ExtractiveSummary(
            (), (), target_sentences, 0, getattr(tokenizer, "mode", "custom")
        )
    ranks = _textrank(terms)
    # Titles are ranking metadata, never text to be quoted. Prefer fuller
    # coverage before centrality so a generic goods clause cannot displace a
    # delivery-deadline clause merely because it shares more graph edges.
    coverage = []
    for passage, group in zip(passages, groups, strict=False):
        words = set(tokenizer(passage.title))
        words.update(term for _, j in group for term in terms[j])
        coverage.append(
            len(query_terms & words) / len(query_terms) if query_terms else 0.0
        )
    best_coverage = max(coverage)
    order = sorted(
        (i for i, group in enumerate(groups) if group and coverage[i] == best_coverage),
        key=lambda i: (-coverage[i], -max(ranks[j] for _, j in groups[i]), i),
    )
    selected, seen = [], set()
    for i in order:
        identifiers = {j for _, j in groups[i]}
        if identifiers - seen:
            selected.append(i)
            seen.update(identifiers)
        if len(seen) >= target_sentences:
            break
    sentences, sources, emitted = [], [], set()
    for i in sorted(selected):
        passage = passages[i]
        sources.append(passage)
        for span, j in groups[i]:
            if j not in emitted:
                sentences.append(
                    SummarySentence(
                        span.text,
                        passage.id,
                        span.start,
                        span.end,
                        float(ranks[j]),
                        coverage[i],
                    )
                )
                emitted.add(j)
    return ExtractiveSummary(
        tuple(sentences),
        tuple(sources),
        target_sentences,
        len(terms),
        getattr(tokenizer, "mode", "custom"),
    )
