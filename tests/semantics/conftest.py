from copy import deepcopy

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.corpus import load_corpus


@pytest.fixture(scope="module")
def corpus_sentences():
    return {
        s["id"]: s
        for s in load_corpus(PROJECT_ROOT / "data/annotation_trial.json")["sentences"]
    }


def variant(sentence, replacements=(), insertions=(), deletions=()):
    """Controlled annotated variations, not extra corpus records."""
    sentence = deepcopy(sentence)
    for identifier, form, lemma in replacements:
        token = sentence["tokens"][identifier - 1]
        assert len(token["components"]) == 1
        token["form"] = token["components"][0]["form"] = form
        token["components"][0]["lemma"] = lemma
    for identifier in sorted(deletions, reverse=True):
        del sentence["tokens"][identifier - 1]
    for before, form, lemma, pos, features in sorted(insertions, reverse=True):
        sentence["tokens"].insert(
            before - 1,
            {
                "id": 0,
                "form": form,
                "components": [
                    {
                        "id": 1,
                        "form": form,
                        "lemma": lemma,
                        "part_of_speech": pos,
                        "features": features,
                    }
                ],
            },
        )
    for i, token in enumerate(sentence["tokens"], 1):
        token["id"] = i
    sentence["text"] = " ".join(t["form"] for t in sentence["tokens"])
    sentence.pop("id", None)
    return sentence
