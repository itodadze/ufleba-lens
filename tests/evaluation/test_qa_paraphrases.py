from shutil import copyfile

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.evaluation.qa_paraphrases import load_round


def test_both_sets_are_valid_and_validation_is_disjoint_from_known_qa_inputs():
    _, books = load_round(PROJECT_ROOT, {f"P{i:03}" for i in range(1, 43)})
    assert len(books["development"]["questions"]) == 32
    assert len(books["validation"]["questions"]) == 24


def test_changed_validation_labels_are_rejected(tmp_path):
    for name in (
        "paraphrase_protocol.json",
        "paraphrases.json",
        "paraphrase_validation.json",
    ):
        target = tmp_path / "data/qa" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(PROJECT_ROOT / "data/qa" / name, target)
    (tmp_path / "data/qa/paraphrase_validation.json").write_text("{}")
    with pytest.raises(ValueError, match="references changed"):
        load_round(tmp_path, {"P001"})
