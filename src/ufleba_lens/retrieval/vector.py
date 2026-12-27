"""Cosine search over local embeddings of unmodified titles and quotations."""

from functools import lru_cache

import numpy as np

from ufleba_lens.retrieval.models import SearchHit
from ufleba_lens.retrieval.tokenizer import SearchTokenizer


def _unit_vectors(values, rows, dimension=None):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] == 0:
        raise ValueError("Embedding output must have one nonempty vector per input")
    if dimension is not None and matrix.shape[1] != dimension:
        raise ValueError("Query and passage embedding dimensions differ")
    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings must contain finite numbers")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embedding vectors must have finite nonzero norms")
    normalized = matrix / norms
    normalized.setflags(write=False)
    return normalized


class VectorIndex:
    method = "vector"

    def __init__(self, passages, encoder):
        self.passages = tuple(passages)
        if not self.passages or len({p.id for p in self.passages}) != len(
            self.passages
        ):
            raise ValueError("A vector index needs passages with unique IDs")
        self.encoder = encoder
        self.tokenizer = SearchTokenizer()
        texts = [p.title + "\n" + p.text for p in self.passages]
        self._matrix = _unit_vectors(encoder.encode_passages(texts), len(texts))
        self._query_vector = lru_cache(maxsize=256)(self._encode_query)

    @property
    def metadata(self):
        return {
            "normalization": "original_text",
            "similarity": "cosine",
            "encoder": self.encoder.metadata,
        }

    def query_terms(self, query):
        return tuple(dict.fromkeys(self.tokenizer(query)))

    def _encode_query(self, query):
        return _unit_vectors(
            self.encoder.encode_queries([query]), 1, self._matrix.shape[1]
        )[0]

    def search(self, query, *, limit=5):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not self.query_terms(query):
            return ()
        scores = np.clip(self._matrix @ self._query_vector(query), -1, 1)
        order = sorted(
            range(len(self.passages)), key=lambda i: (-scores[i], self.passages[i].id)
        )[:limit]
        return tuple(
            SearchHit(self.passages[i], float(scores[i]), vector_score=float(scores[i]))
            for i in order
        )
