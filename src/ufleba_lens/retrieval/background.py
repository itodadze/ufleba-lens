"""Nearest development negatives for open-set relevance filtering.

Examples are embedded as passages so their cosine scores are comparable with
source-passage scores. This is a small nearest-neighbor rejection heuristic,
not a classifier of legal truth or a complete list of unsupported topics.
"""

from functools import lru_cache

import numpy as np

from ufleba_lens.retrieval.vector import _unit_vectors


class BackgroundSpace:
    def __init__(self, encoder, examples):
        self.encoder = encoder
        self.matrix = _unit_vectors(encoder.encode_passages(examples), len(examples))
        self.similarity = lru_cache(maxsize=256)(self._similarity)

    def _similarity(self, query):
        vector = _unit_vectors(
            self.encoder.encode_queries([query]), 1, self.matrix.shape[1]
        )[0]
        return float(np.clip(self.matrix @ vector, -1, 1).max())
