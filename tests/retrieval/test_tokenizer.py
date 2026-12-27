"""Georgian lookup behavior without assuming every FST reading is resolved."""

from types import SimpleNamespace

import pytest

from tests.factories import meaning_morphology
from tests.retrieval.test_bm25 import passage
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.tokenizer import SearchTokenizer


def test_unicode_punctuation_numbers_and_negation():
    tokenize = SearchTokenizer()
    assert tokenize("გარანტია, გარანტია! 14 დღე.") == (
        "გარანტია",
        "გარანტია",
        "14",
        "დღე",
    )
    assert tokenize("გარანტია".upper()) == ("გარანტია",)
    assert tokenize("თუ არ მხოლოდ გარეშე") == ("თუ", "არ", "მხოლოდ", "გარეშე")
    assert not tokenize("რა და ან შესახებ ?")


def test_matching_inflected_words_uses_real_fsts_without_corpus_annotations():
    tokenize = SearchTokenizer(meaning_morphology())
    assert tokenize("გარანტიის") == tokenize("გარანტია") == ("გარანტია",)
    documents = [passage("P001", "გარანტია"), passage("P002", "პირობა")]
    assert (
        BM25Index(documents, tokenizer=tokenize).search("გარანტიის")[0].passage.id
        == "P001"
    )
    assert not BM25Index(documents).search("გარანტიის")


def test_ambiguous_and_unknown_words_keep_their_literal_form():
    readings = [
        MorphAnalysis.create("სხვა", "noun"),
        MorphAnalysis.create("სხვანაირი", "adjective"),
    ]
    engine = SimpleNamespace(
        analyze_word=lambda word: readings if word == "ფორმა" else ()
    )
    tokenize = SearchTokenizer(engine)
    assert tokenize("ფორმა უცნობი") == ("ფორმა", "უცნობი")


def test_same_lemma_with_different_features_is_not_a_lexical_ambiguity():
    engine = SimpleNamespace(
        analyze_word=lambda word: [
            MorphAnalysis.create("გარანტია", "noun", {"case": "genitive"}),
            MorphAnalysis.create("გარანტია", "noun", {"case": "dative"}),
        ]
    )
    assert SearchTokenizer(engine)("გარანტიის") == ("გარანტია",)


@pytest.mark.parametrize(
    "evidence", ["source_form_of", "source_spelling_variant", "source_warning"]
)
def test_weak_readings_do_not_invent_a_match(evidence):
    engine = SimpleNamespace(
        analyze_word=lambda word: [
            MorphAnalysis.create("სხვა", "noun", evidence=evidence)
        ]
    )
    assert SearchTokenizer(engine)("გარანტიის") == ("გარანტიის",)


def test_lookups_are_cached_per_normalizer():
    calls = []

    def readings(word):
        calls.append(word)
        return [MorphAnalysis.create("გარანტია", "noun")]

    tokenize = SearchTokenizer(SimpleNamespace(analyze_word=readings))
    assert tokenize("გარანტიის გარანტიის") == ("გარანტია", "გარანტია")
    tokenize("გარანტიის")
    assert calls == ["გარანტიის"]
