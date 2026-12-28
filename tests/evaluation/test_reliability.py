import json
from shutil import copyfile
from unittest.mock import patch

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation import reliability


def test_round_checks_are_frozen_and_splits_are_valid():
    _, book = reliability.load_round(PROJECT_ROOT, {f"P{i:03}" for i in range(1, 43)})
    assert len(book["qa"]["development"]["questions"]) == 16
    assert len(book["qa"]["validation"]["questions"]) == 12


def test_modified_references_or_historical_reports_are_rejected(tmp_path):
    protocol_path = "data/evaluation/reliability_protocol.json"
    protocol = json.loads((PROJECT_ROOT / protocol_path).read_text())
    for name in [
        protocol_path,
        *protocol["references"],
        *protocol["protected_reports"],
    ]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(PROJECT_ROOT / name, target)
    name = next(iter(protocol["protected_reports"]))
    (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="protected reports changed"):
        reliability.load_round(tmp_path, set())


def test_cli_refuses_to_overwrite_project_data_before_loading_models():
    with (
        patch(
            "sys.argv",
            [
                "reliability",
                str(PROJECT_ROOT),
                "--output",
                str(PROJECT_ROOT / reliability.BASELINE),
            ],
        ),
        pytest.raises(ValueError, match="Preserve project data"),
    ):
        reliability.main()
