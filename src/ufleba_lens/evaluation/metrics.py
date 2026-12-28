"""Explicit Unicode-aware summary metrics and standard translation metrics."""

import re
from collections import Counter

from sacrebleu.metrics import BLEU, CHRF

from ufleba_lens.text import normalize


def precision_recall_f1(tp, fp, fn):
    """Micro counts; an undefined denominator returns 0, never perfect credit."""
    if any(type(n) is not int or n < 0 for n in (tp, fp, fn)):
        raise ValueError("Confusion counts must be nonnegative integers")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def rouge_tokens(text):
    """NFC/casefold Unicode words and numbers; no stemming or English stopwords."""
    if not isinstance(text, str):
        raise TypeError("Metric input must be text")
    return re.findall(r"[^\W_]+", normalize(text))


def _lcs(left, right):
    # One dynamic-programming row; O(n*m) time, O(min(n,m)) memory.
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for word in left:
        current = [0]
        for column, other in enumerate(right, 1):
            current.append(
                previous[column - 1] + 1
                if word == other
                else max(previous[column], current[-1])
            )
        previous = current
    return previous[-1]


def rouge_scores(hypothesis, reference):
    """ROUGE-1 clipped unigram overlap; ROUGE-L whole-summary LCS (not Lsum).

    Precision/recall/F1 are on [0,1]. Empty predictions receive zero while the
    reference must contain tokens. This retains Georgian, unlike ASCII tokenizers.
    """
    predicted, gold = rouge_tokens(hypothesis), rouge_tokens(reference)
    if not gold:
        raise ValueError("A summary reference must contain words or numbers")
    overlaps = {
        "rouge1": sum((Counter(predicted) & Counter(gold)).values()),
        "rougeL": _lcs(predicted, gold),
    }
    return {
        name: precision_recall_f1(shared, len(predicted) - shared, len(gold) - shared)
        for name, shared in overlaps.items()
    }


def translation_scores(hypotheses, references):
    if not hypotheses or len(hypotheses) != len(references):
        raise ValueError(
            "Metrics require equally sized nonempty hypothesis/reference lists"
        )
    bleu, chrf = BLEU(tokenize="13a"), CHRF(char_order=6, word_order=0, beta=2)
    a = bleu.corpus_score(hypotheses, [references])
    b = chrf.corpus_score(hypotheses, [references])
    return {
        "bleu": round(a.score, 4),
        "chrf": round(b.score, 4),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }
