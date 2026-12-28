"""Reject dangling graphs, cycles, stale references and misaligned annotations."""

import json
import shutil
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from tests.semantics.conftest import variant
from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.models import Dependency, Edge
from ufleba_lens.semantics.references import load_references


def test_invalid_dependency_heads_cycles_and_semantic_targets_are_rejected(
    corpus_sentences,
):
    good = analyze(corpus_sentences["I03"])
    for changed in [
        replace(good, edges=(*good.edges, Edge("p12", "missing", "theme"))),
        replace(good, dependencies=(*good.dependencies, Dependency(6, 3, "obj"))),
        replace(
            good,
            dependencies=tuple(
                Dependency(3, 12, "nsubj") if d.dependent == 12 else d
                for d in good.dependencies
            ),
        ),
        replace(good, nodes=(*good.nodes, good.nodes[0])),
        replace(good, nodes=(replace(good.nodes[0], tokens=(999,)), *good.nodes[1:])),
    ]:
        with pytest.raises(ValueError):
            changed.validate()


def test_annotation_alignment_is_checked_before_rules(corpus_sentences):
    sentence = variant(corpus_sentences["I03"])
    sentence["text"] += " სხვა"
    with pytest.raises(ValueError, match="align"):
        analyze(sentence)
    sentence = variant(corpus_sentences["I03"])
    sentence["tokens"][0]["components"][0]["form"] = "სხვა"
    with pytest.raises(ValueError, match="reconstruct"):
        analyze(sentence)


def test_changed_source_or_duplicate_reference_ids_require_review(tmp_path):
    (tmp_path / "data/semantics").mkdir(parents=True)
    (tmp_path / "data/corpus").mkdir(parents=True)
    shutil.copy(
        PROJECT_ROOT / "data/corpus/annotated.json",
        tmp_path / "data/corpus/annotated.json",
    )
    path = tmp_path / "data/semantics/references.json"
    original = json.loads((PROJECT_ROOT / "data/semantics/references.json").read_text())
    book = json.loads(json.dumps(original))
    book["examples"][0]["source_sha256"] = "outdated"
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError, match="changed"):
        load_references(tmp_path)
    original["examples"].append(original["examples"][0])
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="unique"):
        load_references(tmp_path)
