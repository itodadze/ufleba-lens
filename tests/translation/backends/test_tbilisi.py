import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ufleba_lens.translation.backends.tbilisi import (
    EnglishToGeorgianTranslator,
    GeorgianToEnglishTranslator,
    SentenceBudget,
    prepare,
    remove_exact_repetition,
    sentence_count,
)


def test_preprocessing_matches_the_checkpoint_training_format():
    assert prepare("“Hello”—I’m HERE!") == '" hello " - i \' m here !'
    assert prepare("Price: 37.4%\nAI") == "price : 37 . 4 % ai"
    assert sentence_count("Hello. Thank you!") == 2
    assert sentence_count("The price is 37.4 lari.") == 1


def test_only_exact_whole_sentence_decoder_repeats_are_collapsed():
    assert (
        remove_exact_repetition(
            "The order arrived. The order arrived.", "შეკვეთა მოვიდა."
        )
        == "The order arrived."
    )
    for output, source in [
        ("Yes. Yes.", "კი. კი."),
        ("The order arrived. The parcel arrived.", "შეკვეთა მოვიდა."),
        ("The order arrived and the order arrived.", "შეკვეთა მოვიდა."),
        ('"Yes. Yes.', "კი."),
    ]:
        assert remove_exact_repetition(output, source) == output


def test_direction_is_validated_before_loading_torch():
    with pytest.raises(ValueError, match="en → ka"):
        EnglishToGeorgianTranslator(None, None, None).translate("ტექსტი", "ka", "en")


def test_sentence_budget_ends_only_finished_sentences_with_sufficient_eos_probability():
    # This test uses array-like stand-ins; ordinary pytest never imports PyTorch.
    class Scores:
        def __init__(self):
            self.assigned = {}

        def log_softmax(self, dim):
            return self

        def __getitem__(self, index):
            return -2.0 if index[0] == 0 else -10.0

        def __setitem__(self, key, value):
            self.assigned[key] = value

    scores = Scores()
    tokenizer = SimpleNamespace(
        eos_token_id=2,
        decode=lambda ids, **kw: "დასასრული." if ids[0] in {0, 1} else "ჯერ",
    )
    ids = SimpleNamespace(tolist=lambda: [[0], [1], [2]])
    SentenceBudget(tokenizer, 1)(ids, scores)
    assert scores.assigned == {0: float("-inf"), (0, 2): 0.0}


def adapter(monkeypatch, *, length=3, generated=(0, 50, 2)):
    requests = {}

    def tensor(rows):
        requests["input_ids"] = rows
        return rows

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            tensor=tensor,
            ones_like=lambda ids: [[1] * len(ids[0])],
            inference_mode=nullcontext,
        ),
    )
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(LogitsProcessorList=list)
    )

    class Tokenizer:
        eos_token_id, pad_token_id = 2, 1

        def __call__(self, text, **kwargs):
            requests["source"] = text
            assert kwargs == {"add_special_tokens": False}
            return {"input_ids": list(range(10, 10 + length))}

        def decode(self, ids, **kwargs):
            return "შეკვეთა მიღებულია ."

    def generate(**kwargs):
        requests["generation"] = kwargs
        return [SimpleNamespace(tolist=lambda: list(generated))]

    model = SimpleNamespace(generate=generate)
    detokenizer = SimpleNamespace(
        detokenize=lambda words, **kwargs: " ".join(words).replace(" .", ".")
    )
    return EnglishToGeorgianTranslator(model, Tokenizer(), detokenizer), requests


def test_training_input_frame_and_generation_settings_are_explicit(monkeypatch):
    engine, requests = adapter(monkeypatch)
    assert engine.translate("Order received.") == "შეკვეთა მიღებულია."
    assert requests["source"] == "order received ."
    assert requests["input_ids"] == [[0, 10, 11, 12]]
    assert requests["generation"]["num_beams"] == 5
    assert requests["generation"]["eos_token_id"] == 2


def test_no_silent_source_truncation_in_georgian_checkpoint(monkeypatch):
    engine, requests = adapter(monkeypatch, length=128)
    from ufleba_lens.translation.backends.nllb import TranslationInputError

    with pytest.raises(TranslationInputError, match="128"):
        engine.translate("Order received.")
    assert "generation" not in requests


def test_georgian_to_english_uses_the_separate_source_bos_and_eos_frame(monkeypatch):
    base, requests = adapter(monkeypatch)
    base.tokenizer.bos_token_id = 8
    engine = GeorgianToEnglishTranslator(base.model, base.tokenizer, base.detokenizer)
    engine.translate("შეკვეთა მიღებულია.")
    assert requests["source"] == "შეკვეთა მიღებულია."
    assert requests["input_ids"] == [[0, 8, 10, 11, 12, 2]]


def test_unpunctuated_georgian_is_closed_only_for_model_input(monkeypatch):
    base, requests = adapter(monkeypatch)
    base.tokenizer.bos_token_id = 8
    engine = GeorgianToEnglishTranslator(base.model, base.tokenizer, base.detokenizer)
    result = engine.translate("შეკვეთა მიღებულია")
    assert requests["source"].endswith(".") and not result.endswith(".")


@pytest.mark.parametrize("generated", [(0, 50), (0,) * 256 + (2,)])
def test_no_unfinished_or_force_closed_output_is_served(monkeypatch, generated):
    engine, _ = adapter(monkeypatch, generated=generated)
    from ufleba_lens.translation.backends.nllb import TranslationInputError

    with pytest.raises(TranslationInputError, match="length limit"):
        engine.translate("Order received.")
