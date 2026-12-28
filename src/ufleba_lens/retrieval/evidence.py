"""Calibrated relevance filtering, not an answerability or legal-truth checker.

A passage needs informative query-term support or adequate semantic similarity
and separation from the collection median. An optional nearest-negative margin
rejects queries closer to fitted absent-topic examples. These heuristics are
selected on development data; a separate validation set measures their limits.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from ufleba_lens.retrieval.background import BackgroundSpace


@dataclass(frozen=True)
class EvidencePolicy:
    min_coverage: float
    min_cosine: float
    min_contrast: float
    min_weighted_coverage: float | None = None
    min_lexical_cosine: float = -1
    min_semantic_weighted_coverage: float = 0
    prioritize_weighted_support: bool = False
    background_queries: tuple[str, ...] = ()
    min_background_margin: float = -2

    def __post_init__(self):
        for name, lower, upper in (
            ("min_coverage", 0, 1),
            ("min_cosine", -1, 1),
            ("min_contrast", 0, 2),
            ("min_lexical_cosine", -1, 1),
            ("min_semantic_weighted_coverage", 0, 1),
            ("min_background_margin", -2, 2),
        ):
            value = getattr(self, name)
            if (
                type(value) not in {int, float}
                or not math.isfinite(value)
                or not lower <= value <= upper
            ):
                raise ValueError(f"{name} is outside its valid range")
        if type(self.prioritize_weighted_support) is not bool:
            raise ValueError("prioritize_weighted_support must be boolean")
        if not isinstance(self.background_queries, (tuple, list)) or any(
            not isinstance(q, str) or not q.strip() for q in self.background_queries
        ):
            raise ValueError("background_queries must contain nonempty examples")
        object.__setattr__(self, "background_queries", tuple(self.background_queries))
        if self.min_weighted_coverage is not None and (
            type(self.min_weighted_coverage) not in {int, float}
            or not math.isfinite(self.min_weighted_coverage)
            or not 0 <= self.min_weighted_coverage <= 1
        ):
            raise ValueError("min_weighted_coverage is outside its valid range")

    def accepts(self, signal):
        if (
            self.background_queries
            and signal["background_margin"] < self.min_background_margin
        ):
            return False
        lexical = signal["coverage"] >= self.min_coverage
        if self.min_weighted_coverage is not None:
            lexical = signal["weighted_coverage"] >= self.min_weighted_coverage
        return (lexical and signal["cosine"] >= self.min_lexical_cosine) or (
            signal["cosine"] >= self.min_cosine
            and signal["contrast"] >= self.min_contrast
            and signal.get("weighted_coverage", signal["coverage"])
            >= self.min_semantic_weighted_coverage
        )


def passage_signals(query, bm25, vector, *, background=None):
    terms = set(bm25.query_terms(query))
    ranked = vector.search(query, limit=len(vector.passages))
    collection_median = median(h.score for h in ranked) if ranked else 0.0
    signals = {}
    weights = {term: bm25.inverse_document_frequency(term) for term in terms}
    total_weight = sum(weights.values())
    background_cosine = background.similarity(query) if background is not None else None
    for hit in ranked:
        document_terms = set(
            bm25.tokenizer(hit.passage.title + "\n" + hit.passage.text)
        )
        matched = sorted(terms & document_terms)
        signals[hit.passage.id] = {
            "coverage": len(matched) / len(terms) if terms else 0.0,
            "weighted_coverage": sum(weights[t] for t in matched) / total_weight
            if total_weight
            else 0.0,
            "cosine": hit.score,
            "contrast": hit.score - collection_median,
            "matched_terms": matched,
        }
        if background_cosine is not None:
            signals[hit.passage.id].update(
                background_cosine=background_cosine,
                background_margin=hit.score - background_cosine,
            )
    return signals


class EvidenceIndex:
    """Filter the same source-preserving ranking, retaining an audit trail."""

    def __init__(self, index, bm25, vector, policy):
        reference = {p.id: p for p in index.passages}
        if reference != {p.id: p for p in bm25.passages} or reference != {
            p.id: p for p in vector.passages
        }:
            raise ValueError("Evidence checks must use the same source passages")
        self.index, self.bm25, self.vector, self.policy = index, bm25, vector, policy
        self.passages, self.method = index.passages, index.method
        self.background = (
            BackgroundSpace(vector.encoder, policy.background_queries)
            if policy.background_queries
            else None
        )

    @property
    def metadata(self):
        return {
            **self.index.metadata,
            "evidence_policy": asdict(self.policy),
            "evidence_ranking": "weighted_query_support_then_base_rank"
            if self.policy.prioritize_weighted_support
            else "base_rank",
        }

    def query_terms(self, query):
        return self.index.query_terms(query)

    def inspect(self, query, *, limit=5):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        ranked = self.index.search(query, limit=len(self.passages))
        if not ranked:
            return {"status": "insufficient", "hits": (), "checks": []}
        signals = passage_signals(
            query, self.bm25, self.vector, background=self.background
        )
        checks = [
            {
                "passage_id": hit.passage.id,
                **signals[hit.passage.id],
                "accepted": self.policy.accepts(signals[hit.passage.id]),
            }
            for hit in ranked
        ]
        accepted = {c["passage_id"] for c in checks if c["accepted"]}
        hits = [h for h in ranked if h.passage.id in accepted]
        if self.policy.prioritize_weighted_support:
            hits.sort(key=lambda h: -signals[h.passage.id]["weighted_coverage"])
        hits = tuple(hits[:limit])
        return {
            "status": "matched" if hits else "insufficient",
            "hits": hits,
            "checks": checks,
        }

    def search(self, query, *, limit=5):
        return self.inspect(query, limit=limit)["hits"]


def load_quality_config(root, *, encoder_metadata=None):
    root = Path(root)
    data = json.loads(
        (Path(root) / "data/retrieval/quality_config.json").read_text(encoding="utf-8")
    )
    if not isinstance(data, dict) or data.get("schema_version") != "1.0":
        raise ValueError("Expected version 1.0 retrieval quality settings")
    try:
        expected = data["inputs"]["passages.json"]
        policy = EvidencePolicy(**data["evidence_policy"])
        weight = data["bm25_weight"]
    except (KeyError, TypeError) as error:
        raise ValueError("Incomplete retrieval quality settings") from error
    if (
        hashlib.sha256((root / "data/retrieval/passages.json").read_bytes()).hexdigest()
        != expected
    ):
        raise ValueError("Passage data changed; recalibrate retrieval quality settings")
    if encoder_metadata is not None and any(
        data.get("encoder", {}).get(k) != encoder_metadata.get(k)
        for k in ("model_id", "revision")
    ):
        raise ValueError(
            "Embedding model changed; recalibrate retrieval quality settings"
        )
    if type(weight) not in {int, float} or not math.isfinite(weight) or weight <= 0:
        raise ValueError("BM25 weight must be a finite positive number")
    return weight, policy
