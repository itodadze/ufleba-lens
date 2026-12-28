import json
from shutil import copyfile

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.protocol import (
    REFERENCE_FILES,
    audit_saved_reports,
    input_fingerprints,
    known_input_overlap,
    load_checks,
    verify_frozen_references,
)


def test_project_references_are_valid_frozen_and_have_no_known_exact_duplicates():
    book = load_checks(PROJECT_ROOT, {f"P{i:03}" for i in range(1, 43)})
    assert len(book["spelling"]) == 32
    assert not known_input_overlap(PROJECT_ROOT, book)
    assert (
        verify_frozen_references(PROJECT_ROOT)["stage"]
        == "references_frozen_before_first_prediction"
    )


def test_reference_changes_cannot_silently_replace_a_frozen_test(tmp_path):
    for name in (*REFERENCE_FILES, "data/evaluation/protocol.json"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(PROJECT_ROOT / name, target)
    verify_frozen_references(tmp_path)
    (tmp_path / REFERENCE_FILES[0]).write_text("{}")
    with pytest.raises(ValueError, match="changed after being frozen"):
        verify_frozen_references(tmp_path)


def test_run_identity_changes_for_code_and_reference_edits(tmp_path):
    source = tmp_path / "src/ufleba_lens"
    source.mkdir(parents=True)
    data = tmp_path / "data/evaluation"
    data.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("# package")
    (source / "module.py").write_text("# first")
    (data / "checks.json").write_text("{}")
    before = input_fingerprints(tmp_path)
    (source / "module.py").write_text("# revised")
    (data / "checks.json").write_text('{"changed": true}')
    after = input_fingerprints(tmp_path)
    assert before["src/ufleba_lens/module.py"] != after["src/ufleba_lens/module.py"]
    assert before["data/evaluation/checks.json"] != after["data/evaluation/checks.json"]


def test_historical_reports_are_not_assumed_current(tmp_path):
    directory = tmp_path / "data/task"
    directory.mkdir(parents=True)
    (directory / "evaluation.json").write_text(
        json.dumps({"inputs": {"missing.py": "0" * 64}})
    )
    (directory / "other_evaluation.json").write_text("{}")
    rows = audit_saved_reports(tmp_path)
    assert rows[0]["status"] == "stale"
    assert rows[0]["missing"] == ["missing.py"]
    assert rows[1]["status"] == "no_declared_fingerprints"
