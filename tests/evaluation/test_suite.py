import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.suite import main


def test_rerun_cannot_replace_the_original_phase5_baseline(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "suite",
            str(PROJECT_ROOT),
            "--output",
            str(PROJECT_ROOT / "data/evaluation/results.json"),
        ],
    )
    with pytest.raises(ValueError, match="Preserve the first Phase 5 baseline"):
        main()
