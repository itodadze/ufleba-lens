import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ufleba_lens.translation.backends.nllb import (
    LANGUAGES,
    MODEL_REVISION,
    NLLBTranslator,
    TranslationInputError,
)


class Tokenizer:
    eos_token_id = 2
    src_lang = None

    def __init__(self, length=10):
        self.length = length
        self.requests = []

    def __call__(self, text, **kwargs):
        self.requests.append((text, self.src_lang, kwargs))
        return {"input_ids": SimpleNamespace(shape=(1, self.length))}

    def convert_tokens_to_ids(self, language):
        return {"eng_Latn": 10, "kat_Geor": 11}[language]

    def decode(self, ids, **kwargs):
        return "Translated sentence."


def model(tokens=(0, 10, 30, 2)):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return [SimpleNamespace(tolist=lambda: list(tokens))]

    return SimpleNamespace(generate=generate, calls=calls)


@pytest.fixture(autouse=True)
def fake_torch(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )


@pytest.mark.parametrize("source,target", [("ka", "en"), ("en", "ka")])
def test_source_and_target_languages_are_explicit_and_no_truncation(source, target):
    tokenizer, engine = Tokenizer(), model()
    assert NLLBTranslator(engine, tokenizer).translate("Some text.", source, target)
    assert tokenizer.requests[0][1] == LANGUAGES[source]
    assert tokenizer.requests[0][2]["truncation"] is False
    call = engine.calls[0]
    assert call["forced_bos_token_id"] == {"en": 10, "ka": 11}[target]
    assert call["do_sample"] is False and call["num_beams"] == 4


def test_excessive_model_tokens_never_reach_generation():
    engine = model()
    with pytest.raises(TranslationInputError, match="512"):
        NLLBTranslator(engine, Tokenizer(513)).translate("Some text.")
    assert not engine.calls


@pytest.mark.parametrize("tokens", [(), (0, 10, 30)])
def test_unfinished_output_is_rejected(tokens):
    with pytest.raises(TranslationInputError, match="finish"):
        NLLBTranslator(model(tokens), Tokenizer()).translate("Some text.")


def test_model_loading_is_pinned_offline_and_uses_restricted_weights(
    monkeypatch, tmp_path
):
    requests = {}

    def snapshot(*args, **kwargs):
        requests["snapshot"] = kwargs
        return "/prepared/checkpoint"

    def tokenizer(*args, **kwargs):
        requests["tokenizer"] = kwargs
        return Tokenizer()

    engine = SimpleNamespace(to=lambda device: SimpleNamespace(eval=lambda: model()))

    def weights(*args, **kwargs):
        requests["weights"] = kwargs
        return engine

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32"))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
            AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=weights),
        ),
    )
    NLLBTranslator.from_project(tmp_path)
    assert requests["snapshot"]["revision"] == MODEL_REVISION
    assert requests["snapshot"]["local_files_only"] is True
    assert requests["snapshot"]["token"] is False
    assert requests["weights"]["weights_only"] is True
    assert requests["weights"]["trust_remote_code"] is False
