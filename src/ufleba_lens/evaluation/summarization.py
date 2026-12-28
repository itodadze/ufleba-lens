"""ROUGE and source coverage on fixed candidate packs; retrieval is separate."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ufleba_lens.evaluation.metrics import (
    precision_recall_f1,
    rouge_scores,
    rouge_tokens,
)
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.retrieval.passages import load_passages
from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.summarization.extractive import summarize
from ufleba_lens.summarization.sentences import sentence_spans


def load_checks(path, passage_ids, *, allowed_splits=("development", "evaluation")):
    book = json.loads(Path(path).read_text(encoding="utf-8"))
    if book.get("schema_version") != "1.0" or not book.get("cases"):
        raise ValueError("Expected nonempty version 1.0 summary checks")
    seen = set()
    for case in book["cases"]:
        if (
            not isinstance(case, dict)
            or any(
                not isinstance(case.get(k), str) or not case[k].strip()
                for k in ("id", "query", "reference")
            )
            or case["id"] in seen
            or case.get("split") not in allowed_splits
            or type(case.get("target_sentences")) is not int
            or case["target_sentences"] < 1
            or not rouge_tokens(case["reference"])
        ):
            raise ValueError("Invalid summary reference or case metadata")
        for key in ("passage_ids", "relevant_passage_ids"):
            ids = case.get(key)
            if (
                not isinstance(ids, list)
                or not ids
                or any(not isinstance(i, str) or i not in passage_ids for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(
                    "Summary passage IDs must be distinct existing passages"
                )
        if not set(case["relevant_passage_ids"]) <= set(case["passage_ids"]):
            raise ValueError(
                "Relevant summary evidence must belong to the candidate pack"
            )
        seen.add(case["id"])
    return book


def evaluate_cases(cases, passages, *, tokenizer=None):
    """Keep empty summaries, all cases and soft budget overruns in denominators."""
    by_id = {p.id: p for p in passages}
    rows = []
    for case in cases:
        sources = [by_id[i] for i in case["passage_ids"]]
        result = summarize(
            sources,
            query=case["query"],
            target_sentences=case["target_sentences"],
            tokenizer=tokenizer,
        )
        # Standard lead baseline: first N complete sentences, same candidate order.
        lead = " ".join(
            span.text
            for span in [s for p in sources for s in sentence_spans(p.text)][
                : case["target_sentences"]
            ]
        )
        expected, selected = (
            set(case["relevant_passage_ids"]),
            {p.id for p in result.passages},
        )
        exact = [
            s.text == by_id[s.passage_id].text[s.start : s.end]
            for s in result.sentences
        ]
        rows.append(
            {
                **case,
                "hypothesis": result.text,
                "status": result.status,
                "scores": rouge_scores(result.text, case["reference"]),
                "lead_scores": rouge_scores(lead, case["reference"]),
                "lead": lead,
                "selected_passage_ids": sorted(selected),
                "source_coverage": precision_recall_f1(
                    len(expected & selected),
                    len(selected - expected),
                    len(expected - selected),
                ),
                "source_sentences": len(exact),
                "exact_source_sentences": sum(exact),
                "output_sentences": len(result.sentences),
                "candidate_sentences": result.candidate_sentences,
                "output_tokens": len(rouge_tokens(result.text)),
                "omitted_passage_ids": list(getattr(result, "omitted_passage_ids", ())),
                "uncovered_query_terms": list(
                    getattr(result, "uncovered_query_terms", ())
                ),
                "output_to_input_token_ratio": round(
                    len(rouge_tokens(result.text))
                    / max(1, sum(len(rouge_tokens(p.text)) for p in sources)),
                    4,
                ),
            }
        )
    sets = {}
    for split in sorted({c["split"] for c in rows}):
        group = [r for r in rows if r["split"] == split]
        score_means = defaultdict(dict)
        for method, field in (("textrank", "scores"), ("lead", "lead_scores")):
            for metric in ("rouge1", "rougeL"):
                score_means[method][metric] = {
                    measure: round(
                        sum(r[field][metric][measure] for r in group) / len(group), 4
                    )
                    for measure in ("precision", "recall", "f1")
                }
        sets[split] = {
            "cases": len(group),
            "mean_scores": dict(score_means),
            "source_coverage": precision_recall_f1(
                *(
                    sum(r["source_coverage"][key] for r in group)
                    for key in ("tp", "fp", "fn")
                )
            ),
            "nonempty_outputs": sum(bool(r["hypothesis"]) for r in group),
            "source_sentences": sum(r["source_sentences"] for r in group),
            "exact_source_sentences": sum(r["exact_source_sentences"] for r in group),
            "soft_budget_overruns": sum(
                r["output_sentences"] > r["target_sentences"] for r in group
            ),
            "output_sentences": sum(r["output_sentences"] for r in group),
            "output_tokens": sum(r["output_tokens"] for r in group),
            "mean_output_to_input_token_ratio": round(
                sum(r["output_to_input_token_ratio"] for r in group) / len(group), 4
            ),
        }
    return {"sets": sets, "cases": rows}


def evaluate(root, *, morphology=None):
    root = Path(root)
    passages = load_passages(
        root / "data/retrieval/passages.json", corpus_path=root / CORPUS_PATH
    )
    book = load_checks(
        root / "data/summarization/checks.json", {p.id for p in passages}
    )
    return {
        "schema_version": "1.0",
        "note": book["note"],
        "method": "coverage_aware_textrank",
        "normalization": "fst_lemmas" if morphology is not None else "surface",
        "metric_definition": "Unicode NFC/casefold words and numbers; no stemming. ROUGE-1 clipped multiset overlap and whole-summary ROUGE-L LCS, not Lsum. Macro-average per-case precision/recall/F1 in [0,1]. Fixed candidate packs isolate summarization; evidence coverage is not factual correctness.",
        **evaluate_cases(
            book["cases"], passages, tokenizer=SearchTokenizer(morphology)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.root)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["sets"], indent=2))


if __name__ == "__main__":
    main()
