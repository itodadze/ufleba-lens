"""Reference-overlap metrics shared by translation evaluation commands."""

from sacrebleu.metrics import BLEU, CHRF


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
