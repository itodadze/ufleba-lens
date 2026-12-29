import json
from shutil import copyfile
from unittest.mock import patch

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation import qa_broadening


def test_new_round_keeps_frozen_references_and_distinct_splits():
    _, books = qa_broadening.load_round(
        PROJECT_ROOT, {f"P{i:03}" for i in range(1, 43)}
    )
    assert len(books["development"]["questions"]) == 44
    assert len(books["validation"]["questions"]) == 32


def test_tampered_historical_reports_cannot_be_used_as_preserved_baselines(tmp_path):
    name = "data/qa/broad_protocol.json"
    protocol = json.loads((PROJECT_ROOT / name).read_text())
    for source in [name, *protocol["references"], *protocol["protected_reports"]]:
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(PROJECT_ROOT / source, target)
    (tmp_path / next(iter(protocol["protected_reports"]))).write_text("{}")
    with pytest.raises(ValueError, match="historical reports changed"):
        qa_broadening.load_round(tmp_path, set())


def test_cli_protects_project_data_before_loading_expensive_resources():
    with (
        patch(
            "sys.argv",
            [
                "qa_broadening",
                str(PROJECT_ROOT),
                "--output",
                str(PROJECT_ROOT / qa_broadening.BASELINE),
            ],
        ),
        pytest.raises(ValueError, match="Preserve historical"),
    ):
        qa_broadening.main()
