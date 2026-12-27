"""Shared source-preserving hits with separate lexical, cosine and rank scores."""

from dataclasses import asdict, dataclass

from ufleba_lens.retrieval.passages import Passage


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float
    matched_terms: tuple[str, ...] = ()
    bm25_score: float | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    vector_rank: int | None = None

    def to_dict(self):
        return asdict(self)
