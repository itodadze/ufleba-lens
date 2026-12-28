"""Validate references, detect known-input overlap and fingerprint evaluation runs."""

import ast
import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ufleba_lens.evaluation.qa import validate_checks as validate_qa
from ufleba_lens.evaluation.retrieval import validate_queries
from ufleba_lens.spelling.models import apply_edits
from ufleba_lens.text import normalize, tokenize

REFERENCE_FILES = ("data/evaluation/checks.json", "data/summarization/checks.json")
DEVELOPMENT_FILES = (
    "data/corpus/annotated.json",
    "data/spelling/cases.json",
    "data/retrieval/queries.json",
    "data/retrieval/paraphrase_queries.json",
    "data/retrieval/fresh_queries.json",
    "data/retrieval/calibration_negatives.json",
    "data/qa/checks.json",
    "data/semantics/coverage_cases.json",
    "data/fol/examples.json",
    "data/translation/checks.json",
    "data/translation/benchmark.json",
    "data/translation/final_checks.json",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_key(text):
    return tuple(
        normalize(t.form) for t in tokenize(text) if any(c.isalnum() for c in t.form)
    )


def _texts(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"text", "query", "ka", "en", "corrected"} and isinstance(
                item, str
            ):
                yield item
            else:
                yield from _texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)


def known_input_overlap(root, book):
    root = Path(root)
    known = {}
    for name in DEVELOPMENT_FILES:
        for text in _texts(json.loads((root / name).read_text(encoding="utf-8"))):
            known.setdefault(text_key(text), set()).add(name)
    for path in (root / "tests").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and len(node.value) > 12
            ):
                known.setdefault(text_key(node.value), set()).add(
                    str(path.relative_to(root))
                )
    overlap = []
    for section, cases in (
        *((name, book[name]) for name in ("spelling", "retrieval", "semantics", "fol")),
        ("questions", book["qa"]["questions"]),
        ("statements", book["qa"]["statements"]),
    ):
        for case in cases:
            matches = known.get(text_key(case.get("text", case.get("query"))), set())
            if matches:
                overlap.append(
                    {"section": section, "id": case["id"], "known_in": sorted(matches)}
                )
    return overlap


def load_checks(root, passage_ids):
    book = json.loads((Path(root) / REFERENCE_FILES[0]).read_text(encoding="utf-8"))
    if (
        not isinstance(book, dict)
        or book.get("schema_version") != "1.0"
        or not isinstance(book.get("protocol"), dict)
    ):
        raise ValueError("Expected version 1.0 Phase 5 reference protocol")
    for section in ("spelling", "retrieval", "semantics", "fol"):
        rows, seen = book.get(section), set()
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty Phase 5 section: {section}")
        for case in rows:
            if (
                not isinstance(case, dict)
                or not isinstance(case.get("id"), str)
                or not case["id"]
                or case["id"] in seen
            ):
                raise ValueError(
                    "Reference IDs must be nonempty and unique within a task"
                )
            seen.add(case["id"])
            text = case.get("query" if section == "retrieval" else "text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Reference input must be nonempty text")
            if section == "spelling":
                try:
                    corrected = apply_edits(
                        text,
                        [
                            (e["start"], e["end"], e["original"], e["replacement"])
                            for e in case["edits"]
                        ],
                    )
                except (KeyError, TypeError) as error:
                    raise ValueError("Malformed spelling gold edit") from error
                if corrected != case.get("corrected") or not isinstance(
                    case.get("category"), str
                ):
                    raise ValueError(
                        "Gold edits must reproduce the reference correction"
                    )
            elif section == "semantics":
                expected = case.get("expected", {})
                if expected.get("status") not in {"supported", "unresolved"} or (
                    expected["status"] == "supported"
                    and not {
                        "rule",
                        "predicate",
                        "operator",
                        "scope",
                        "polarity",
                        "roles",
                    }
                    <= set(expected)
                ):
                    raise ValueError(
                        "Semantic reference needs roles and scope or explicit abstention"
                    )
            elif section == "fol" and (
                case.get("status")
                not in {
                    "supported",
                    "unsupported",
                    "ambiguous",
                }
                or (case["status"] == "supported")
                != isinstance(case.get("expected_ascii"), str)
            ):
                raise ValueError(
                    "FOL references require a formula exactly when supported"
                )
    validate_queries(
        {"schema_version": "1.0", "queries": book["retrieval"]}, passage_ids
    )
    validate_qa(book.get("qa"), passage_ids)
    return book


def verify_frozen_references(root):
    root = Path(root)
    manifest = json.loads(
        (root / "data/evaluation/protocol.json").read_text(encoding="utf-8")
    )
    if set(manifest.get("references", {})) != set(REFERENCE_FILES):
        raise ValueError("Frozen reference manifest is incomplete")
    if any(
        sha256(root / name) != digest for name, digest in manifest["references"].items()
    ):
        raise ValueError(
            "Phase 5 references changed after being frozen; preserve the original check and version new references explicitly"
        )
    return manifest


def input_fingerprints(root):
    root = Path(root)
    paths = list((root / "src").rglob("*.py")) + [root / "pyproject.toml"]
    for path in (root / "data").rglob("*"):
        if not path.is_file() or path.suffix not in {".json", ".csv", ".gz"}:
            continue
        if (
            "raw" in path.parts
            or "evaluation" in path.name
            or path.name == "results.json"
        ):
            continue
        paths.append(path)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(set(paths))}


def environment():
    packages = {}
    for name in (
        "numpy",
        "pyfoma",
        "sacrebleu",
        "sentence-transformers",
        "transformers",
        "torch",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages}


def audit_saved_reports(root):
    """A matching fingerprint checks declared inputs only, never reference quality."""
    root, rows = Path(root).resolve(), []
    for path in sorted((root / "data").rglob("*evaluation*.json")):
        book = json.loads(path.read_text(encoding="utf-8"))
        declared = {
            **book.get("inputs", {}),
            **book.get("model", {}).get("inputs", {}),
            **book.get("model", {}).get("implementation_inputs", {}),
        }
        changed, missing, unverifiable = [], [], []
        for name, digest in declared.items():
            candidate = Path(name)
            candidate = candidate if candidate.is_absolute() else root / candidate
            if (
                not candidate.is_relative_to(root)
                or not isinstance(digest, str)
                or len(digest) != 64
            ):
                unverifiable.append(name)
            elif not candidate.is_file():
                missing.append(name)
            elif sha256(candidate) != digest:
                changed.append(name)
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "status": "no_declared_fingerprints"
                if not declared
                else "stale"
                if changed or missing
                else "partially_verifiable"
                if unverifiable
                else "declared_fingerprints_match",
                "declared_inputs": len(declared),
                "changed": changed,
                "missing": missing,
                "unverifiable": unverifiable,
            }
        )
    return rows
