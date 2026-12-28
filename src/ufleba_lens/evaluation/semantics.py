"""Diagnostic graph/role/scope agreement on five authored semantic references.

Reviewed and automatic morphology are measured separately. These development
checks are not independent accuracy, legal truth verification or QA performance.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.raw import analyze_text
from ufleba_lens.semantics.references import load_references
from ufleba_lens.text import tokenize

_ROLES = {
    "agent",
    "patient",
    "recipient",
    "instrument",
    "theme",
    "cause",
    "authority",
    "legal_basis",
    "holder",
    "quantity",
}


def _coverage_differences(analysis, expected):
    """Check authored role/scope expectations without generating gold from rules."""
    if expected["status"] == "unresolved":
        return (
            []
            if analysis.status in {"unsupported", "ambiguous"} and not analysis.nodes
            else ["Expected abstention without a graph"]
        )
    if analysis.status != "supported":
        return ["Expected a complete supported graph"]
    differences = []
    if analysis.rule != expected["rule"]:
        differences.append("Wrong construction")
    predicates = [n for n in analysis.nodes if n.kind == "predicate"]
    operators = [
        n
        for n in analysis.nodes
        if n.kind == "operator" and n.label == expected["operator"]
    ]
    if (
        len(predicates) != 1
        or predicates[0].label != expected["predicate"]
        or len(operators) != 1
    ):
        return [*differences, "Wrong action or modal operator"]
    predicate, operator = predicates[0], operators[0]
    properties = dict(predicate.properties)
    if (
        properties.get("scope") != expected["scope"]
        or properties.get("polarity") != expected["polarity"]
    ):
        differences.append("Wrong action scope or polarity")
    labels = {n.id: n.label for n in analysis.nodes}
    roles = {
        (e.relation, labels[e.target])
        for e in analysis.edges
        if e.source == predicate.id and e.relation in _ROLES
    }
    if roles != set(expected["roles"].items()):
        differences.append("Wrong action roles")
    if not any(
        e.source == operator.id and e.target == predicate.id and e.relation == "scope"
        for e in analysis.edges
    ):
        differences.append("Missing modal scope")
    if not any(
        e.source == operator.id
        and labels[e.target] == expected["roles"]["agent"]
        and e.relation == "holder"
        for e in analysis.edges
    ):
        differences.append("Wrong permission/obligation holder")
    return differences


def evaluate_coverage(root, morphology):
    book = json.loads(
        (Path(root) / "data/semantics/coverage_cases.json").read_text(encoding="utf-8")
    )
    if book.get("schema_version") != "1.0" or not book.get("cases"):
        raise ValueError("Expected nonempty version 1.0 semantic coverage cases")
    return evaluate_coverage_cases(book["cases"], morphology, note=book["note"])


def evaluate_coverage_cases(cases, morphology, *, note="Authored project checks"):
    rows = []
    for case in cases:
        predicted = analyze_text(case["text"], morphology).analysis.validate()
        differences = _coverage_differences(predicted, case["expected"])
        rows.append(
            {
                "id": case["id"],
                "status": predicted.status,
                "expected_status": case["expected"]["status"],
                "text": case["text"],
                "expected": case["expected"],
                "analysis": predicted.to_dict(),
                "matched": not differences,
                "differences": differences,
            }
        )
    return {
        "total": len(rows),
        "matched": sum(c["matched"] for c in rows),
        "cases": rows,
        "note": note,
    }


def _signatures(analysis):
    return {
        "dependencies": {
            (d.head, d.dependent, d.relation) for d in analysis.dependencies
        },
        "semantic_nodes": {
            (n.id, n.kind, n.label, n.tokens, n.properties) for n in analysis.nodes
        },
        "semantic_edges": {(e.source, e.target, e.relation) for e in analysis.edges},
        "roles": {
            (e.source, e.target, e.relation)
            for e in analysis.edges
            if e.relation in _ROLES
        },
        "references": {
            (e.source, e.target, e.relation)
            for e in analysis.edges
            if e.relation == "coreference"
        },
        "sense_decisions": {(d.tokens, d.interpretation) for d in analysis.decisions},
    }


def evaluate(root, *, morphology=None):
    root = Path(root)
    automatic = morphology is not None
    counts, cases = {}, []
    for reference in load_references(root):
        selection = {}
        if automatic:
            result = analyze_text(reference.sentence["text"], morphology)
            predicted = result.analysis
            selection = result.to_dict()["selection"]
        else:
            predicted = analyze(reference.sentence)
        actual, gold = _signatures(predicted), _signatures(reference.expected)
        differences = {}
        if (
            automatic
            and tuple(t.form for t in tokenize(reference.sentence["text"]))
            != reference.expected.token_forms
        ):
            differences["tokenization"] = (
                "Automatic boundaries differ from reviewed anchors; graph scores use surface-token IDs."
            )
        for name, expected in gold.items():
            found = actual[name]
            counts.setdefault(name, Counter()).update(
                tp=len(found & expected),
                fp=len(found - expected),
                fn=len(expected - found),
            )
            if found != expected:
                differences[name] = {
                    "missing": sorted(map(str, expected - found)),
                    "extra": sorted(map(str, found - expected)),
                }
        cases.append(
            {
                "sentence_id": reference.sentence["id"],
                "status": predicted.status,
                "unattached_tokens": predicted.unattached_tokens,
                "exact": not differences,
                "differences": differences,
                **(
                    {"selection": selection, "notes": predicted.notes}
                    if automatic
                    else {}
                ),
            }
        )
    metrics = {}
    for name, count in counts.items():
        precision = count["tp"] / max(1, count["tp"] + count["fp"])
        recall = count["tp"] / max(1, count["tp"] + count["fn"])
        metrics[name] = {
            **count,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(1e-12, precision + recall), 4),
        }
    paths = [
        root / CORPUS_PATH,
        root / "data/semantics/references.json",
        Path(__file__),
    ]
    paths.extend((root / "src/ufleba_lens/semantics").glob("*.py"))
    if automatic:
        paths.append(root / "data/semantics/coverage_cases.json")
        paths.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
        paths.extend((root / "data/fst/verbs/expanded").glob("*"))
        paths.extend((root / "data/fst/lexical").glob("*"))
        paths.extend(
            root / p
            for p in (
                "data/fst/expanded/nouns.csv",
                "data/fst/lexical_reviews.json",
                "src/ufleba_lens/text.py",
            )
        )
    return {
        "schema_version": "1.0",
        "input_mode": "automatic_fst" if automatic else "reviewed_corpus_morphology",
        "cases": cases,
        "metrics": metrics,
        **({"coverage": evaluate_coverage(root, morphology)} if automatic else {}),
        "inputs": {
            str(
                p.relative_to(root.resolve()) if p.is_absolute() else p
            ): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
        "note": (
            "Five authored development references with automatic FST morphology and construction-based selection. The lexicon and patterns were developed using these examples. "
            if automatic
            else "Five authored development references with supplied reviewed morphology. "
        )
        + "Scores measure agreement with these references, not general parsing, independent expert accuracy, legal validity or QA performance. Core graphs use surface tokens, not component-level UD.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--input-mode", choices=("reviewed", "automatic"), default="reviewed"
    )
    args = parser.parse_args()
    morphology = None
    if args.input_mode == "automatic":
        from ufleba_lens.morphology.analyzer import MorphologyAnalyzer

        morphology = MorphologyAnalyzer.from_project(args.root)
    report = evaluate(args.root, morphology=morphology)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cases": len(report["cases"]),
                "input_mode": report["input_mode"],
                "exact": sum(c["exact"] for c in report["cases"]),
                "metrics": report["metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
