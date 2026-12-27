"""Calibrated relevance filtering, not an answerability or legal-truth checker.

A passage needs enough matching query words, or both a high cosine and a clear
separation from the collection's median cosine. Thresholds are selected using
development data; the fresh-query set is reserved for subsequent evaluation.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class EvidencePolicy:
    min_coverage: float
    min_cosine: float
    min_contrast: float

    def __post_init__(self):
        for name, lower, upper in (
            ("min_coverage", 0, 1),
            ("min_cosine", -1, 1),
            ("min_contrast", 0, 2),
        ):
            value = getattr(self, name)
            if (
                type(value) not in {int, float}
                or not math.isfinite(value)
                or not lower <= value <= upper
            ):
                raise ValueError(f"{name} is outside its valid range")

    def accepts(self, signal):
        return signal["coverage"] >= self.min_coverage or (
            signal["cosine"] >= self.min_cosine
            and signal["contrast"] >= self.min_contrast
        )


def passage_signals(query, bm25, vector):
    terms = set(bm25.query_terms(query))
    ranked = vector.search(query, limit=len(vector.passages))
    background = median(h.score for h in ranked) if ranked else 0.0
    signals = {}
    for hit in ranked:
        document_terms = set(
            bm25.tokenizer(hit.passage.title + "\n" + hit.passage.text)
        )
        matched = sorted(terms & document_terms)
        signals[hit.passage.id] = {
            "coverage": len(matched) / len(terms) if terms else 0.0,
            "cosine": hit.score,
            "contrast": hit.score - background,
            "matched_terms": matched,
        }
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

    @property
    def metadata(self):
        return {**self.index.metadata, "evidence_policy": asdict(self.policy)}

    def query_terms(self, query):
        return self.index.query_terms(query)

    def inspect(self, query, *, limit=5):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        ranked = self.index.search(query, limit=len(self.passages))
        if not ranked:
            return {"status": "insufficient", "hits": (), "checks": []}
        signals = passage_signals(query, self.bm25, self.vector)
        checks = [
            {
                "passage_id": hit.passage.id,
                **signals[hit.passage.id],
                "accepted": self.policy.accepts(signals[hit.passage.id]),
            }
            for hit in ranked
        ]
        accepted = {c["passage_id"] for c in checks if c["accepted"]}
        hits = tuple(h for h in ranked if h.passage.id in accepted)[:limit]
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
