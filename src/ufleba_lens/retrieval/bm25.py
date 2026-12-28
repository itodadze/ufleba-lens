"""Inspectable BM25 ranking over titles and quoted passage text.

IDF(t) = log(1 + (N - df(t) + .5) / (df(t) + .5)).
Each distinct query term contributes IDF(t) * tf * (k1 + 1) /
(tf + k1 * (1 - b + b * document_length / average_length)).
Context notes, source metadata and annotations are never indexed as evidence.
Scores express lexical relevance, not truth, answer confidence or legal validity.
"""

import math
from collections import Counter, defaultdict

from ufleba_lens.retrieval.models import SearchHit
from ufleba_lens.retrieval.tokenizer import SearchTokenizer


class BM25Index:
    method = "bm25"

    def __init__(self, passages, *, tokenizer=None, k1=1.2, b=0.75):
        if type(k1) not in {int, float} or not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be a finite positive number")
        if type(b) not in {int, float} or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be a finite number between 0 and 1")
        self.passages = tuple(passages)
        if not self.passages or len({p.id for p in self.passages}) != len(
            self.passages
        ):
            raise ValueError("An index needs passages with unique IDs")
        self.tokenizer = tokenizer if tokenizer is not None else SearchTokenizer()
        self.k1, self.b = k1, b
        self._postings = defaultdict(list)
        self._lengths = []
        for i, passage in enumerate(self.passages):
            counts = Counter(self.tokenizer(passage.title + "\n" + passage.text))
            self._lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self._postings[term].append((i, frequency))
        self.average_length = sum(self._lengths) / len(self.passages)
        if not self.average_length:
            raise ValueError("No indexable terms in the passages")
        self._idf = {
            term: math.log1p(
                (len(self.passages) - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for term, postings in self._postings.items()
        }

    def query_terms(self, query):
        return tuple(dict.fromkeys(self.tokenizer(query)))

    def inverse_document_frequency(self, term):
        """Unseen query terms receive the maximum IDF, not zero importance."""
        return self._idf.get(term, math.log1p((len(self.passages) + 0.5) / 0.5))

    @property
    def metadata(self):
        return {"normalization": self.tokenizer.mode, "k1": self.k1, "b": self.b}

    def search(self, query, *, limit=5):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        scores, matched = defaultdict(float), defaultdict(list)
        for term in self.query_terms(query):
            for index, frequency in self._postings.get(term, ()):
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self._lengths[index] / self.average_length
                )
                scores[index] += (
                    self._idf[term] * frequency * (self.k1 + 1) / denominator
                )
                matched[index].append(term)
        order = sorted(scores, key=lambda i: (-scores[i], self.passages[i].id))[:limit]
        return tuple(
            SearchHit(
                self.passages[i], scores[i], tuple(matched[i]), bm25_score=scores[i]
            )
            for i in order
        )
