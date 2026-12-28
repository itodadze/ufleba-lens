"""Five authored/reviewed FOL checks; formula matches are development checks."""

import argparse
import hashlib
import json
from pathlib import Path

from ufleba_lens.fol.examples import load_examples
from ufleba_lens.fol.translator import translate
from ufleba_lens.paths import CORPUS_PATH


def evaluate(root):
    root = Path(root).resolve()
    rows = []
    for example in load_examples(root):
        result = translate(example.text)
        actual = result.formula.render(ascii=True) if result.formula else None
        rows.append(
            {
                "id": example.id,
                "origin": example.origin,
                "sentence_id": example.sentence_id,
                "text": example.text,
                "construction": example.construction,
                "status": result.status,
                "expected_ascii": example.expected_ascii,
                "actual_ascii": actual,
                "matched": actual == example.expected_ascii
                and result.syntax.construction == example.construction
                if result.syntax
                else False,
                "source": example.source,
                "context": example.context,
            }
        )
    paths = [
        root / "data/fol/examples.json",
        root / CORPUS_PATH,
        root / "src/ufleba_lens/corpus.py",
        root / "src/ufleba_lens/text.py",
        Path(__file__),
    ]
    paths.extend((root / "src/ufleba_lens/fol").glob("*.py"))
    return {
        "schema_version": "1.0",
        "note": "Exact matches to five development references, not held-out semantic accuracy. Three quantifier exercises are authored; two sentences are corpus quotations. Generic closure and the first-order obligation relation are explicit modeling choices. Finite-structure unit checks test scope behavior, not general logical validity.",
        "metrics": {
            "examples": len(rows),
            "formula_and_construction_matches": sum(r["matched"] for r in rows),
            "corpus_quotations": sum(r["origin"] == "corpus" for r in rows),
            "authored_exercises": sum(r["origin"] == "authored" for r in rows),
        },
        "examples": rows,
        "inputs": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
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
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
