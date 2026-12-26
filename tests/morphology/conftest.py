"""Small compiled morphology fixture shared by integration tests."""

import pytest

from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.lexical import LexicalFST
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.morphology.nouns.fst import NounEntry, NounFST
from ufleba_lens.morphology.verbs.fst import VerbFST, VerbRule


@pytest.fixture(scope="module")
def analyzer():
    nouns = NounFST(
        [
            NounEntry("ნივთი", "ნივთ", "ნივთ", "consonant_stable"),
            NounEntry("რეკლამა", "რეკლამა", "რეკლამ", "vowel_a_truncating"),
            NounEntry("ფოტო", "ფოტო", "ფოტო", "vowel_o_stable"),
        ]
    )
    verbs = VerbFST(
        rules=[VerbRule("მიღება", "მიიღებს", "future", "მი", "იღებ", "v_s_en")]
    )
    lexical = LexicalFST(
        [
            (
                "მე",
                MorphAnalysis.create(
                    "მე", "pronoun", {"case": "nominative", "person": 1}
                ),
            ),
            (
                "ჩემ",
                MorphAnalysis.create(
                    "მე", "pronoun", {"case": "genitive", "person": 1}
                ),
            ),
        ],
        adjectives=["ვალდებული", "კარგი"],
    )
    return MorphologyAnalyzer(nouns, verbs, lexical)
