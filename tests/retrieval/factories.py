"""Explicit test vectors; these stand-ins test mechanics, not model quality."""

import numpy as np


class MatrixEncoder:
    def __init__(self, passages, query):
        self.metadata = {"model_id": "explicit-test-vectors", "revision": "test"}
        self.passages = passages
        self.query = query
        self.document_calls, self.query_calls = [], []

    def encode_passages(self, texts):
        self.document_calls.append(tuple(texts))
        return np.asarray(self.passages)

    def encode_queries(self, texts):
        self.query_calls.append(tuple(texts))
        return np.asarray([self.query for _ in texts])
