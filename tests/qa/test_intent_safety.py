"""Question-topic safety and conservative use of FST alternatives."""

from types import SimpleNamespace

from tests import PROJECT_ROOT
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.qa.engine import Answerer
from ufleba_lens.qa.lexical import QuestionLexicon
from ufleba_lens.retrieval.bm25 import BM25Index
from ufleba_lens.retrieval.passages import load_passages


def answerer(morphology=None):
    passages = load_passages(
        PROJECT_ROOT / "data/retrieval/passages.json",
        corpus_path=PROJECT_ROOT / "data/corpus/annotated.json",
    )
    return Answerer(BM25Index(passages), morphology=morphology)


def test_money_return_is_not_routed_to_the_identical_goods_return_quantity():
    result = answerer().answer(
        "ონლაინ ნაყიდი წიგნი უკან გავაგზავნე. ფული რამდენ დღეში ბრუნდება?"
    )
    assert result["status"] == "answered"
    assert result["parts"][0]["relation"] == "refund_days"
    assert result["evidence_passage_ids"] == ["P007"]


def test_decimal_does_not_hide_the_refund_subject():
    result = answerer().answer("ონლაინ ნაყიდი ნივთის ფულის დაბრუნების ვადა 14.5 დღეა?")
    assert result["parts"][0]["relation"] == "refund_days"
    assert result["parts"][0]["value"] == 14


def test_vague_period_start_abstains_and_explains_the_ambiguity():
    result = answerer().answer("ონლაინ შეძენა გავაუქმე. დაბრუნების ვადა საიდან იწყება?")
    assert result["status"] == "unsupported" and not result["hops"]
    assert "separate" in result["parts"][0]["reason"]


def test_fst_lemma_handles_a_stem_alternation():
    morphology = SimpleNamespace(
        analyze_word=lambda word: (
            (MorphAnalysis.create("შეცვლა", "verb"),) if word == "შეიცვალოს" else ()
        )
    )
    result = answerer(morphology).answer("კომერციულით კანონისმიერი გარანტია შეიცვალოს?")
    assert result["status"] == "answered"
    assert result["parts"][0]["relation"] == "guarantee_replaces"


def test_competing_fst_verb_senses_cannot_be_overridden_by_a_matching_root():
    morphology = SimpleNamespace(
        analyze_word=lambda word: tuple(
            MorphAnalysis.create(lemma, "verb") for lemma in ("ბრუნება", "შეცვლა")
        )
    )
    lexical = QuestionLexicon(morphology)
    assert not lexical.matches(("ბრუნდება",), "return", lambda forms: True)


def test_circulation_is_not_assumed_to_mean_a_refund():
    morphology = SimpleNamespace(
        analyze_word=lambda word: (
            (MorphAnalysis.create("ბრუნვა", "verb"),) if word == "ბრუნავს" else ()
        )
    )
    result = answerer(morphology).answer("ონლაინ ფული რამდენ დღეში ბრუნავს?")
    assert result["status"] == "unsupported"
    assert not result["evidence_passage_ids"]


def test_dictionary_change_exchange_alternatives_agree_on_a_domain_concept():
    morphology = SimpleNamespace(
        analyze_word=lambda word: tuple(
            MorphAnalysis.create(lemma, "verb")
            for lemma in ("შეცვლა", "გამოცვლა", "გაცვლა", "ცვლა")
        )
    )
    lexical = QuestionLexicon(morphology)
    assert lexical.matches(("ცვლის",), "replace", lambda forms: False)


def test_equal_reviewed_competitors_still_abstain():
    morphology = SimpleNamespace(
        analyze_word=lambda word: tuple(
            MorphAnalysis.create(lemma, "verb", evidence="reviewed")
            for lemma in ("შეცვლა", "ბრუნვა")
        )
    )
    assert not QuestionLexicon(morphology).matches(
        ("ცვლის",), "replace", lambda forms: True
    )
