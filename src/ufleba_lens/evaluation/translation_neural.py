"""Compare controlled, pretrained and hybrid translation on frozen broad references.

Predictions are cached by reference hash and model/generation metadata. All cases,
including failed/empty outputs, stay in BLEU/chrF denominators. References never
enter the model input. The evaluation set is not used to tune model settings.
"""

import argparse
import hashlib
import json
from pathlib import Path

from ufleba_lens.evaluation.translation import overlap_scores
from ufleba_lens.translation.benchmark import load_benchmark
from ufleba_lens.translation.engine import translate as controlled_translate
from ufleba_lens.translation.neural import TranslationInputError
from ufleba_lens.translation.pretrained import PretrainedTranslator
from ufleba_lens.translation.quality import assess


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(root, model, *, cache_path=None, benchmark_name="benchmark.json"):
    root = Path(root).resolve()
    book = load_benchmark(root, benchmark_name)
    metadata = model.metadata
    identity = {
        "benchmark_sha256": _sha(root / "data/translation" / benchmark_name),
        "model": metadata,
        "inference_code_sha256": {
            name: _sha(root / f"src/ufleba_lens/translation/{name}.py")
            for name in ("neural", "georgian_model", "pretrained")
        },
    }
    predictions = {}
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("identity") == identity:
            predictions = cached["predictions"]
    rows = []
    for case in book["cases"]:
        for source, target in (("ka", "en"), ("en", "ka")):
            key = case["id"] + ":" + source
            if key not in predictions:
                try:
                    output = model.translate(case[source], source, target)
                    predictions[key] = {"text": output, "error": None}
                except (TranslationInputError, RuntimeError) as error:
                    predictions[key] = {"text": "", "error": str(error)}
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    pending = cache_path.with_suffix(".tmp")
                    pending.write_text(
                        json.dumps(
                            {"identity": identity, "predictions": predictions},
                            ensure_ascii=False,
                            indent=2,
                        )
                        + "\n"
                    )
                    pending.replace(cache_path)
                print(
                    f"{key}: {predictions[key]['text'] or predictions[key]['error']}",
                    flush=True,
                )
            prediction = predictions[key]
            controlled = controlled_translate(case[source], source, target)
            hybrid = (
                controlled.text or ""
                if controlled.status in {"supported", "ambiguous"}
                else prediction["text"]
            )
            outputs = {
                "controlled": controlled.text or "",
                "neural": prediction["text"],
                "hybrid": hybrid,
            }
            rows.append(
                {
                    "id": case["id"],
                    "split": case["split"],
                    "corpus_id": case["corpus_id"],
                    "direction": f"{source}_to_{target}",
                    "source": case[source],
                    "reference": case[target],
                    "outputs": outputs,
                    "neural_error": prediction["error"],
                    "controlled_status": controlled.status,
                    "controlled_reason": controlled.reason,
                    "hybrid_method": "controlled"
                    if controlled.status in {"supported", "ambiguous"}
                    else "pretrained",
                    "checks": {
                        name: assess(case[source], text, source, target)
                        if text
                        else None
                        for name, text in outputs.items()
                    },
                }
            )
    sets = {}
    for split in ("development", "evaluation"):
        if not any(row["split"] == split for row in rows):
            continue
        sets[split] = {}
        for direction in ("ka_to_en", "en_to_ka"):
            group = [
                r for r in rows if r["split"] == split and r["direction"] == direction
            ]
            sets[split][direction] = {}
            for method in ("controlled", "neural", "hybrid"):
                checked = [r["checks"][method] for r in group if r["checks"][method]]
                sets[split][direction][method] = {
                    "cases": len(group),
                    "nonempty_outputs": len(checked),
                    "ambiguous_rule_abstentions": sum(
                        r["controlled_status"] == "ambiguous" for r in group
                    )
                    if method in {"controlled", "hybrid"}
                    else 0,
                    **overlap_scores(
                        [r["outputs"][method] for r in group],
                        [r["reference"] for r in group],
                    ),
                    "numeric_mismatches": sum(
                        c["numbers"]["status"] == "mismatch" for c in checked
                    ),
                    "quantity_unit_mismatches": sum(
                        c["quantities"]["status"] == "mismatch" for c in checked
                    ),
                    "meaning_comparisons_available": sum(
                        c["meaning"]["status"] != "unavailable" for c in checked
                    ),
                    "meaning_mismatches": sum(
                        c["meaning"]["status"] == "mismatch" for c in checked
                    ),
                }
    paths = [
        root / "data/translation" / benchmark_name,
        root / "data/annotation_trial.json",
        root / "pyproject.toml",
        Path(__file__),
    ]
    paths.extend((root / "src/ufleba_lens/translation").glob("*.py"))
    return {
        "schema_version": "1.0",
        "note": book["note"]
        + (
            " This earlier 40-pair set has been inspected and now serves as diagnostic/development evidence. Use final_checks.json for the subsequent reserved project check."
            if benchmark_name == "benchmark.json"
            else ""
        ),
        "identity": identity,
        "limits": "Assistant-authored references, one reference per sentence, no independent human quality score. BLEU/chrF cannot establish preserved legal meaning. No claims about unseen pretraining data. Numerical checks cover digits and a few unit types; meaning comparison availability is reported separately. Diagnostic checks were developed during error analysis, including evaluation errors; their counts are not held-out detector accuracy. Translation model choice and decoding were fixed using development inputs only.",
        "sets": sets,
        "cases": rows,
        "inputs": {str(p.relative_to(root)): _sha(p) for p in paths},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--benchmark",
        default="benchmark.json",
        help="Reference filename in data/translation",
    )
    args = parser.parse_args()
    model = PretrainedTranslator.from_project(args.root)
    report = evaluate(
        args.root,
        model,
        cache_path=args.root
        / f".cache/translation/{Path(args.benchmark).stem}_predictions.json",
        benchmark_name=args.benchmark,
    )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["sets"], indent=2), flush=True)


if __name__ == "__main__":
    main()
