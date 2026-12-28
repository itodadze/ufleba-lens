from types import SimpleNamespace

import pytest

from ufleba_lens.translation.service import Translator
from ufleba_lens.translation.validation import ModelUnavailable, TranslationInputError


def forbidden():
    pytest.fail("The neural model should not load for this request")


def test_hybrid_supported_rules_are_lazy_and_meaning_checked():
    result = Translator(forbidden).translate(
        "მოვაჭრე ვალდებულია მომხმარებელს თანხა დაუბრუნოს."
    )
    assert result["method"] == "controlled_semantic_transfer_with_noun_fst"
    assert result["target_meaning_checked"] is True
    assert result["checks"]["meaning"]["status"] == "matched"


def test_hybrid_keeps_known_scope_ambiguity_untranslated():
    result = Translator(forbidden).translate(
        "The consumer may not withdraw the consent.", "en", "ka"
    )
    assert result["status"] == "ambiguous" and result["translation"] is None


def test_hybrid_broader_wording_calls_only_the_model_with_source_text():
    calls = []

    def translate(text, source, target):
        calls.append((text, source, target))
        return "The item ordered online arrived damaged."

    model = SimpleNamespace(translate=translate, metadata={"revision": "test"})
    result = Translator(lambda: model).translate(
        "ინტერნეტით შეკვეთილი ნივთი დაზიანებული ჩამოვიდა."
    )
    assert len(calls) == 1 and calls[0][1:] == ("ka", "en")
    assert result["method"] == "pretrained" and result["translation"]
    assert result["target_meaning_checked"] is False
    assert result["checks"]["meaning"]["status"] == "unavailable"


def test_neural_modality_reversal_is_visible_as_needs_review():
    model = SimpleNamespace(
        translate=lambda *a: "The trader must not return the money to the consumer.",
        metadata={},
    )
    result = Translator(lambda: model).translate(
        "მოვაჭრე ვალდებულია მომხმარებელს თანხა დაუბრუნოს.", method="neural"
    )
    assert result["status"] == "needs_review"
    assert result["checks"]["meaning"]["differences"] == ["modality"]
    assert result["target_meaning_checked"] is False


def test_changed_quantity_is_warned_without_an_unjustified_automatic_repair():
    model = SimpleNamespace(translate=lambda *a: "Delivery costs 50 lari.", metadata={})
    result = Translator(lambda: model).translate("მიწოდების საფასური 5 ლარია.")
    assert result["status"] == "needs_review" and "50" in result["translation"]
    assert result["checks"]["numbers"]["status"] == "mismatch"


@pytest.mark.parametrize("text", ["", "  ", "123", "ა" * 1501])
def test_invalid_requests_do_not_load_the_model(text):
    result = Translator(forbidden).translate(text)
    assert result["status"] == "unsupported" and result["translation"] is None


def test_missing_model_is_an_explicit_error_and_not_a_fake_fallback():
    def missing():
        raise ModelUnavailable("download needed")

    with pytest.raises(ModelUnavailable, match="download needed"):
        Translator(missing).translate("ამანათი დაიკარგა.")


def test_no_truncated_output_is_served():
    def limited(*args):
        raise TranslationInputError("Input exceeds 512 model tokens")

    model = SimpleNamespace(translate=limited, metadata={})
    result = Translator(lambda: model).translate("ამანათი დაიკარგა.")
    assert result["status"] == "unsupported" and result["translation"] is None


@pytest.mark.parametrize("method", ["wrong", ""])
def test_unknown_method_rejected(method):
    with pytest.raises(ValueError):
        Translator(forbidden).translate("ტექსტი", method=method)


def test_controlled_only_keeps_unsupported_text_explicit():
    result = Translator(forbidden).translate("ამანათი დაიკარგა.", method="controlled")
    assert result["status"] == "unsupported" and result["translation"] is None
