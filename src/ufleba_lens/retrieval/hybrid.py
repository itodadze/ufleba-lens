"""Reciprocal rank fusion: combine ranks without mixing incompatible scores.

Each candidate contributes 1/(rrf_k + rank) from each ranking it appears in.
Vector neighbors are not a determination that an answer exists in the corpus.
"""

import math

from ufleba_lens.retrieval.models import SearchHit


class HybridIndex:
    method = "hybrid"

    def __init__(self, bm25, vector, *, rrf_k=60, candidate_limit=20, bm25_weight=1.0):
        if (
            type(bm25_weight) not in {int, float}
            or not math.isfinite(bm25_weight)
            or bm25_weight <= 0
        ):
            raise ValueError("BM25 weight must be a finite positive number")
        if (
            type(rrf_k) is not int
            or rrf_k < 1
            or type(candidate_limit) is not int
            or candidate_limit < 1
        ):
            raise ValueError(
                "Fusion constant and candidate limit must be positive integers"
            )
        if {p.id: p for p in bm25.passages} != {p.id: p for p in vector.passages}:
            raise ValueError(
                "Lexical and vector indexes must contain the same source passages"
            )
        self.bm25, self.vector = bm25, vector
        self.passages, self.tokenizer = bm25.passages, bm25.tokenizer
        self.rrf_k, self.candidate_limit = rrf_k, candidate_limit
        self.bm25_weight = bm25_weight

    @property
    def metadata(self):
        return {
            **self.bm25.metadata,
            "fusion": "reciprocal_rank",
            "rrf_k": self.rrf_k,
            "candidate_limit": self.candidate_limit,
            "bm25_weight": self.bm25_weight,
            "encoder": self.vector.encoder.metadata,
        }

    def query_terms(self, query):
        return self.bm25.query_terms(query)

    def search(self, query, *, limit=5):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        candidates = {}
        for name, index in (("bm25", self.bm25), ("vector", self.vector)):
            for rank, hit in enumerate(
                index.search(query, limit=self.candidate_limit), 1
            ):
                record = candidates.setdefault(
                    hit.passage.id,
                    {"passage": hit.passage, "score": 0.0, "matched_terms": ()},
                )
                weight = self.bm25_weight if name == "bm25" else 1.0
                record["score"] += weight / (self.rrf_k + rank)
                record[name + "_score"] = hit.score
                record[name + "_rank"] = rank
                if name == "bm25":
                    record["matched_terms"] = hit.matched_terms
        order = sorted(
            candidates,
            key=lambda identifier: (-candidates[identifier]["score"], identifier),
        )[:limit]
        return tuple(SearchHit(**candidates[identifier]) for identifier in order)
