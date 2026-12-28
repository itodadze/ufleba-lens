"""Small real FST backend; correction answers are independent test expectations."""

import gzip
import json

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.lexical import LexicalFST
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.morphology.nouns.fst import (
    CASES,
    NUMBERS,
    NounEntry,
    NounFST,
    realizations,
)
from ufleba_lens.morphology.verbs.fst import (
    VerbAnalysis,
    VerbFeatures,
    VerbForm,
    VerbFST,
    rule_forms,
)
from ufleba_lens.morphology.verbs.lexicon import _read_rules
from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.spelling.distance import CandidateIndex
from ufleba_lens.spelling.language_model import NgramModel
from ufleba_lens.spelling.rules import PERSONAL_HOSTS, POSTPOSITIONS, SUBJECTS
from ufleba_lens.text import tokenize


@pytest.fixture(scope="module")
def checker():
    noun_entries = [
        NounEntry(
            word, word[:-1] if kind.startswith("consonant_") else word, alternate, kind
        )
        for word, alternate, kind in [
            ("ნივთი", "ნივთ", "consonant_stable"),
            ("პროდუქტი", "პროდუქტ", "consonant_stable"),
            ("ამანათი", "ამანათ", "consonant_stable"),
            ("წიგნი", "წიგნ", "consonant_stable"),
            ("მომხმარებელი", "მომხმარებლ", "consonant_syncopating"),
            ("მოვაჭრე", "მოვაჭრ", "vowel_e_truncating"),
            ("მყიდველი", "მყიდველ", "consonant_stable"),
            ("თანხა", "თანხ", "vowel_a_truncating"),
            ("ხელშეკრულება", "ხელშეკრულებ", "vowel_a_truncating"),
            ("ფოტო", "ფოტო", "vowel_o_stable"),
            ("ექიმი", "ექიმ", "consonant_stable"),
            ("სტუდენტი", "სტუდენტ", "consonant_stable"),
            ("წერილი", "წერილ", "consonant_stable"),
            ("დავალება", "დავალებ", "vowel_a_truncating"),
            ("ქვა", "ქვ", "vowel_a_truncating"),
            ("აზრი", "აზრ", "consonant_stable"),
        ]
    ]
    directory = PROJECT_ROOT / "data/fst/verbs"
    rules = _read_rules(directory / "rules.csv")
    forms = [
        VerbForm(
            r["form"],
            VerbAnalysis(
                r["lemma"],
                "verbal_noun",
                r["source_citation"],
                VerbFeatures(**r["features"]),
                "reviewed",
            ),
        )
        for r in json.loads((directory / "forms.json").read_text())
    ]
    purchase_verbs = {"შეძენა", "ყიდვა", "მოტანა", "მიტანა"}
    rules.extend(
        r
        for r in _read_rules(directory / "expanded/rules.csv")
        if r.lemma in purchase_verbs
    )
    with gzip.open(
        directory / "expanded/forms.jsonl.gz", "rt", encoding="utf-8"
    ) as stream:
        for line in stream:
            row = json.loads(line)
            if row["lemma"] in purchase_verbs or row["form"] == "მოსულა":
                forms.append(
                    VerbForm(
                        row["form"],
                        VerbAnalysis(
                            row["lemma"],
                            row["lemma_convention"],
                            row["source_citation"],
                            VerbFeatures(**row["features"]),
                            row["evidence"],
                        ),
                    )
                )
    lexical = [
        (
            word,
            MorphAnalysis.create(
                word, "pronoun", {"case": "nominative", "person": p, "number": n}
            ),
        )
        for word, (p, n) in SUBJECTS.items()
    ]
    lexical += [
        (word, MorphAnalysis.create(word, "adposition")) for word in POSTPOSITIONS
    ]
    lexical += [
        (
            word,
            MorphAnalysis.create(
                word, "pronoun", {"case": "dative", "number": "singular"}
            ),
        )
        for word in PERSONAL_HOSTS
    ]
    lexical += [
        (
            word,
            MorphAnalysis.create(
                word, "pronoun", {"case": "genitive", "number": "singular"}
            ),
        )
        for word in ("ჩემ", "ის", "მისი")
    ]
    lexical.append(("კარგად", MorphAnalysis.create("კარგად", "adverb")))
    lexical.extend(
        (word, MorphAnalysis.create(word, "adverb"))
        for word in ("რატომ", "გუშინ", "დღეს", "ხვალ", "ჯერ")
    )
    lexical.append(("არ", MorphAnalysis.create("არ", "particle")))
    lexical.append(("და", MorphAnalysis.create("და", "coordinating_conjunction")))
    lexical.append(
        ("ჩემი", MorphAnalysis.create("ჩემი", "pronoun", {"case": "nominative"}))
    )
    lexical.extend(
        (word, MorphAnalysis.create(word, "numeral"))
        for word in ("სამი", "სამ", "ხუთი", "ორი", "რვა")
    )
    backend = MorphologyAnalyzer(
        NounFST(noun_entries),
        VerbFST(forms, rules),
        LexicalFST(lexical, adjectives=["კარგი", "დაზიანებული", "მიწოდებული"]),
    )
    words = {word for word, _ in lexical}
    for entry in noun_entries:
        for case in CASES:
            for number in NUMBERS:
                words.update(realizations(entry, case=case, number=number))
    words.update(item.form for rule in rules for item in rule_forms(rule))
    words.update(item.form for item in forms)
    for adjective in ("კარგი", "დაზიანებული", "მიწოდებული"):
        for case in CASES:
            words.update(
                backend.generate(adjective, "adjective", case=case, number="singular")
            )
    sentences = [
        "ჩვენ მივიღეთ დაზიანებული ნივთი .",
        "მე მივიღე ნივთი .",
        "შენ მიიღე ნივთი .",
        "თქვენ მიიღეთ ნივთი .",
        "მოვაჭრის მიერ მიწოდებული ნივთი დაზიანებულია .",
    ]
    words.update(backend.lexical.derived_adverbs)
    model = NgramModel([[t.form for t in tokenize(s)] for s in sentences])
    return SpellChecker(backend, CandidateIndex(words), model)
