"""Coverage-aware TextRank over unchanged source sentences.

TF-IDF cosine builds the sentence graph for weighted PageRank. Query coverage
in sentences and editorial titles keeps selection on topic; marginal coverage
and relevance choose complementary groups. Without overlap use centrality alone.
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
from ufleba_lens.summarization.selection import Group, select_groups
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
    method: str = "coverage_aware_textrank"
    omitted_passage_ids: tuple[str, ...] = ()
    uncovered_query_terms: tuple[str, ...] = ()
    review_passage_ids: tuple[str, ...] = ()

    @property
    def text(self):
        return " ".join(sentence.text for sentence in self.sentences)

    @property
    def status(self):
        return "summarized" if self.sentences else "insufficient_evidence"

    @property
    def budget_exceeded(self):
        return len(self.sentences) > self.target_sentences

    @property
    def coverage_status(self):
        if self.omitted_passage_ids:
            return "limited_budget"
        if self.review_passage_ids or self.uncovered_query_terms:
            return "uncertain_relevance"
        return "lexical_matches_only"

    def to_dict(self):
        return {
            **asdict(self),
            "text": self.text,
            "status": self.status,
            "budget_exceeded": self.budget_exceeded,
            "coverage_status": self.coverage_status,
        }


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

    Keep retrieval order and within-passage sentence order in the output. The
    first complete group may exceed the target to preserve its conditions;
    subsequent groups must fit. Omitted candidates and unmatched query terms
    are exposed, but are not a semantic completeness assessment.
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
    # Titles are relevance metadata, never output text. Selection is statistical;
    # reference labels, passage IDs and topic inventories never select evidence.
    candidates = [
        Group(
            i,
            frozenset(j for _, j in group),
            tuple(tokenizer(passage.title))
            + tuple(term for _, j in group for term in terms[j]),
            float(max((ranks[j] for _, j in group), default=0)),
        )
        for i, (passage, group) in enumerate(zip(passages, groups, strict=True))
    ]
    selection = select_groups(candidates, query_terms, target_sentences)
    coverage = [
        len(query_terms & set(g.terms)) / len(query_terms) if query_terms else 0
        for g in candidates
    ]
    sentences, sources, emitted = [], [], set()
    for i in selection.indices:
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
        omitted_passage_ids=tuple(passages[i].id for i in selection.omitted_indices),
        uncovered_query_terms=selection.uncovered_terms,
        review_passage_ids=tuple(passages[i].id for i in selection.review_indices),
    )
