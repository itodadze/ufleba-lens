"""Check real FST traversal against explicit paradigms, ambiguity and new entries.

Expected forms are written independently of the production ending tables.
Corpus evidence is a development check, not held-out accuracy measurement.
"""

import csv
import json
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.morphology.nouns.fst import (
    CASES,
    NounAnalysis,
    NounEntry,
    NounFST,
    NounVariant,
    realizations,
)

ROOT = PROJECT_ROOT
SEED = ROOT / "data/fst/nouns.csv"

# Case order: nominative, ergative, dative, genitive, instrumental, adverbial, vocative.
# A pipe separates supported alternative spellings of the same analysis.
PARADIGMS = [
    (
        "ნივთი",
        "ნივთი ნივთმა ნივთს ნივთის ნივთით ნივთად ნივთო",
        "ნივთები ნივთებმა ნივთებს ნივთების ნივთებით ნივთებად ნივთებო",
    ),
    (
        "ფასი",
        "ფასი ფასმა ფასს ფასის ფასით ფასად ფასო",
        "ფასები ფასებმა ფასებს ფასების ფასებით ფასებად ფასებო",
    ),
    (
        "ხარჯი",
        "ხარჯი ხარჯმა ხარჯს ხარჯის ხარჯით ხარჯად ხარჯო",
        "ხარჯები ხარჯებმა ხარჯებს ხარჯების ხარჯებით ხარჯებად ხარჯებო",
    ),
    (
        "მომხმარებელი",
        "მომხმარებელი მომხმარებელმა მომხმარებელს მომხმარებლის მომხმარებლით მომხმარებლად მომხმარებელო",
        "მომხმარებლები მომხმარებლებმა მომხმარებლებს მომხმარებლების მომხმარებლებით მომხმარებლებად მომხმარებლებო",
    ),
    (
        "საქონელი",
        "საქონელი საქონელმა საქონელს საქონლის საქონლით საქონლად საქონელო",
        "საქონლები საქონლებმა საქონლებს საქონლების საქონლებით საქონლებად საქონლებო",
    ),
    (
        "ხელშეკრულება",
        "ხელშეკრულება ხელშეკრულებამ ხელშეკრულებას ხელშეკრულების ხელშეკრულებით ხელშეკრულებად ხელშეკრულებავ|ხელშეკრულებაო",
        "ხელშეკრულებები ხელშეკრულებებმა ხელშეკრულებებს ხელშეკრულებების ხელშეკრულებებით ხელშეკრულებებად ხელშეკრულებებო",
    ),
    (
        "შეკვეთა",
        "შეკვეთა შეკვეთამ შეკვეთას შეკვეთის შეკვეთით შეკვეთად შეკვეთავ|შეკვეთაო",
        "შეკვეთები შეკვეთებმა შეკვეთებს შეკვეთების შეკვეთებით შეკვეთებად შეკვეთებო",
    ),
    (
        "ვადა",
        "ვადა ვადამ ვადას ვადის ვადით ვადად ვადავ|ვადაო",
        "ვადები ვადებმა ვადებს ვადების ვადებით ვადებად ვადებო",
    ),
    (
        "თანხა",
        "თანხა თანხამ თანხას თანხის თანხით თანხად თანხავ|თანხაო",
        "თანხები თანხებმა თანხებს თანხების თანხებით თანხებად თანხებო",
    ),
    (
        "მოვაჭრე",
        "მოვაჭრე მოვაჭრემ მოვაჭრეს მოვაჭრის მოვაჭრით მოვაჭრედ მოვაჭრევ|მოვაჭრეო",
        "მოვაჭრეები მოვაჭრეებმა მოვაჭრეებს მოვაჭრეების მოვაჭრეებით მოვაჭრეებად მოვაჭრეებო",
    ),
    (
        "მხარე",
        "მხარე მხარემ მხარეს მხარის მხარით მხარედ მხარევ|მხარეო",
        "მხარეები მხარეებმა მხარეებს მხარეების მხარეებით მხარეებად მხარეებო",
    ),
    (
        "ფოტო",
        "ფოტო ფოტომ ფოტოს ფოტოს ფოტოთი ფოტოდ ფოტოვ",
        "ფოტოები ფოტოებმა ფოტოებს ფოტოების ფოტოებით ფოტოებად ფოტოებო",
    ),
]
EXPECTED = [
    (lemma, number, case, tuple(sorted(forms.split("|"))))
    for lemma, singular, plural in PARADIGMS
    for number, paradigm in (("singular", singular), ("plural", plural))
    for case, forms in zip(CASES, paradigm.split(), strict=True)
]


@pytest.fixture(scope="module")
def nouns():
    return NounFST.from_csv(SEED)


@pytest.mark.parametrize("lemma,number,case,forms", EXPECTED)
def test_generation_and_inverse_analysis_match_independent_paradigms(
    nouns, lemma, number, case, forms
):
    assert nouns.generate(lemma, case=case, number=number) == forms
    for form in forms:
        assert NounAnalysis(lemma, case, number) in nouns.analyze(form)


def test_stable_vowel_stem_preserves_case_ambiguity(nouns):
    assert set(nouns.analyze("ფოტოს")) == {
        NounAnalysis("ფოტო", "dative", "singular"),
        NounAnalysis("ფოტო", "genitive", "singular"),
    }
    assert all(reading.part_of_speech == "noun" for reading in nouns.analyze("ფოტოს"))


@pytest.mark.parametrize(
    "form",
    ["მომხმარებელის", "საქონელის", "შეკვეთაები", "მხარები", "ფოტის", "ფოტები"],
)
def test_incorrect_stem_changes_are_not_accepted(nouns, form):
    assert nouns.analyze(form) == ()


@pytest.mark.parametrize("form", ["", "უცნობი", "ნივთის.", " ნივთის", "ნივთის "])
def test_unknown_or_non_exact_words_return_no_analysis(nouns, form):
    assert nouns.analyze(form) == ()


@pytest.mark.parametrize("lemma", ["", "უცნობი", "წიგნი", "ნივთი+noun"])
def test_generation_does_not_guess_unregistered_lemmas(nouns, lemma):
    assert nouns.generate(lemma, case="genitive") == ()


@pytest.mark.parametrize("form", ["ნივთზე", "ნივთში"])
def test_postpositions_remain_a_separate_segmentation_task(nouns, form):
    assert nouns.analyze(form) == ()


@pytest.mark.parametrize(
    "features", [{"case": "accusative"}, {"case": "genitive", "number": "dual"}]
)
def test_invalid_feature_requests_are_distinct_from_unknown_words(nouns, features):
    with pytest.raises(ValueError):
        nouns.generate("ნივთი", **features)


def test_word_inputs_must_be_strings(nouns):
    with pytest.raises(TypeError):
        nouns.analyze(None)
    with pytest.raises(TypeError):
        nouns.generate(12, case="genitive")


def test_new_lexical_entry_reuses_rules_without_code_changes():
    nouns = NounFST([NounEntry("წიგნი", "წიგნ", "წიგნ", "consonant_stable")])
    assert nouns.generate("წიგნი", case="genitive") == ("წიგნის",)
    assert nouns.generate("წიგნი", case="nominative", number="plural") == ("წიგნები",)
    assert nouns.analyze("წიგნებით") == (
        NounAnalysis("წიგნი", "instrumental", "plural"),
    )


def test_homonymous_lemma_can_have_different_stem_patterns():
    nouns = NounFST(
        [
            NounEntry("თვალი", "თვალ", "თვალ", "consonant_stable"),
            NounEntry("თვალი", "თვალ", "თვლ", "consonant_syncopating"),
        ]
    )
    assert nouns.generate("თვალი", case="genitive") == ("თვალის", "თვლის")
    assert nouns.analyze("თვალი") == (NounAnalysis("თვალი", "nominative", "singular"),)


def test_seed_examples_retain_their_original_corpus_locations_and_analyses(nouns):
    corpus = json.loads(
        (ROOT / "data/annotation_trial.json").read_text(encoding="utf-8")
    )
    sentences = {s["id"]: s for s in corpus["sentences"]}
    with SEED.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    for row in rows:
        sentence = sentences[row["corpus_sentence_id"]]
        token = next(
            t for t in sentence["tokens"] if t["id"] == int(row["corpus_token_id"])
        )
        component = next(
            c for c in token["components"] if c["id"] == int(row["corpus_component_id"])
        )
        expected = NounAnalysis(
            row["lemma"], row["attested_case"], row["attested_number"]
        )
        assert component["lemma"] == expected.lemma
        assert component["form"] == row["attested_form"]
        assert component["features"]["case"] == expected.case
        assert component["features"]["number"] == expected.number
        assert expected in nouns.analyze(component["form"])


def test_csv_loader_uses_only_lexical_fields(tmp_path):
    path = tmp_path / "nouns.csv"
    path.write_text(
        "lemma,stem,alternate_stem,inflection_class\nწიგნი,წიგნ,წიგნ,consonant_stable\n",
        encoding="utf-8",
    )
    nouns = NounFST.from_csv(path)
    assert nouns.generate("წიგნი", case="dative") == ("წიგნს",)


@pytest.mark.parametrize(
    "content,match",
    [
        ("lemma,stem\nნივთი,ნივთ\n", "requires these columns"),
        ("lemma,stem,alternate_stem,inflection_class\n", "must not be empty"),
        (
            "lemma,stem,alternate_stem,inflection_class\nნივთი,ნივთ,ნივთ,unknown\n",
            "line 2",
        ),
        (
            "lemma,stem,alternate_stem,inflection_class\nნივთი,ნივთ\n",
            "line 2",
        ),
    ],
)
def test_invalid_csv_fails_with_a_useful_error(tmp_path, content, match):
    path = tmp_path / "nouns.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        NounFST.from_csv(path)


@pytest.mark.parametrize(
    "changes",
    [
        {"lemma": ""},
        {"lemma": "ნივთი+noun"},
        {"stem": " ნივთ"},
        {"stem": "ნივთა"},
        {"alternate_stem": "ნვთ"},
        {"inflection_class": "unknown"},
        {"inflection_class": "consonant_syncopating"},
        {"inflection_class": "vowel_a_truncating"},
    ],
)
def test_inconsistent_lexical_entries_are_rejected(changes):
    entry = NounEntry("ნივთი", "ნივთ", "ნივთ", "consonant_stable")
    with pytest.raises(ValueError):
        replace(entry, **changes)


def test_empty_duplicate_and_non_entry_lexicons_are_rejected():
    entry = NounEntry("ნივთი", "ნივთ", "ნივთ", "consonant_stable")
    with pytest.raises(ValueError, match="empty"):
        NounFST([])
    with pytest.raises(ValueError, match="Duplicate"):
        NounFST([entry, entry])
    with pytest.raises(TypeError):
        NounFST(["ნივთი"])


ADDED_ENTRIES = (
    NounEntry("ქვეყანა", "ქვეყანა", "ქვეყნ", "vowel_a_syncopating_truncating"),
    NounEntry("ღვინო", "ღვინო", "ღვინ", "vowel_o_truncating"),
    NounEntry(
        "დრო",
        "დრო",
        "დრო",
        "vowel_o_stable",
        variants=(
            NounVariant("genitive", "singular", "დროის"),
            NounVariant("genitive", "singular", "დროსი"),
            NounVariant("instrumental", "singular", "დროით"),
            NounVariant("instrumental", "singular", "დროთ"),
        ),
    ),
)
ADDED_PARADIGMS = (
    (
        "ქვეყანა",
        "ქვეყანა ქვეყანამ ქვეყანას ქვეყნის ქვეყნით ქვეყნად ქვეყანავ|ქვეყანაო",
        "ქვეყნები ქვეყნებმა ქვეყნებს ქვეყნების ქვეყნებით ქვეყნებად ქვეყნებო",
    ),
    (
        "ღვინო",
        "ღვინო ღვინომ ღვინოს ღვინის ღვინით ღვინოდ ღვინოვ",
        "ღვინოები ღვინოებმა ღვინოებს ღვინოების ღვინოებით ღვინოებად ღვინოებო",
    ),
    (
        "დრო",
        "დრო დრომ დროს დროის|დროს|დროსი დროით|დროთ|დროთი დროდ დროვ",
        "დროები დროებმა დროებს დროების დროებით დროებად დროებო",
    ),
)
ADDED_EXPECTED = [
    (lemma, number, case, tuple(sorted(forms.split("|"))))
    for lemma, singular, plural in ADDED_PARADIGMS
    for number, paradigm in (("singular", singular), ("plural", plural))
    for case, forms in zip(CASES, paradigm.split(), strict=True)
]


@pytest.fixture(scope="module")
def added_nouns():
    return NounFST(ADDED_ENTRIES)


@pytest.mark.parametrize("lemma,number,case,forms", ADDED_EXPECTED)
def test_new_patterns_and_variants_in_both_directions(
    added_nouns, lemma, number, case, forms
):
    assert added_nouns.generate(lemma, case=case, number=number) == forms
    for form in forms:
        assert NounAnalysis(lemma, case, number) in added_nouns.analyze(form)
    entry = next(entry for entry in ADDED_ENTRIES if entry.lemma == lemma)
    assert realizations(entry, case=case, number=number) == forms


def test_combined_class_generalizes_to_a_different_lexical_entry():
    fst = NounFST(
        [NounEntry("ქარხანა", "ქარხანა", "ქარხნ", "vowel_a_syncopating_truncating")]
    )
    assert fst.generate("ქარხანა", case="adverbial") == ("ქარხნად",)
    assert fst.generate("ქარხანა", case="nominative", number="plural") == ("ქარხნები",)
    assert fst.analyze("ქარხნის") == (NounAnalysis("ქარხანა", "genitive", "singular"),)


def test_time_variants_preserve_case_ambiguity_and_do_not_change_other_o_stems(
    added_nouns, nouns
):
    assert set(added_nouns.analyze("დროს")) == {
        NounAnalysis("დრო", "dative", "singular"),
        NounAnalysis("დრო", "genitive", "singular"),
    }
    assert nouns.analyze("ფოტოსი") == (NounAnalysis("ფოტო", "genitive", "singular"),)
    assert nouns.generate("ფოტო", case="genitive") == ("ფოტოს",)
    assert added_nouns.analyze("ღვინოს") == (
        NounAnalysis("ღვინო", "dative", "singular"),
    )


@pytest.mark.parametrize(
    "form",
    ["ქვეყანები", "ქვეყანად", "ქვეყანით", "ღვინები", "ღვინად", "დროშის", "დროსიები"],
)
def test_new_paths_reject_incorrect_stems_and_copied_variants(added_nouns, form):
    assert added_nouns.analyze(form) == ()


def test_variants_round_trip_through_json_and_csv(tmp_path):
    entry = ADDED_ENTRIES[2]
    row = entry.to_row()
    assert NounEntry.from_row(row) == entry
    assert json.loads(row["variants"])[0] == {
        "case": "genitive",
        "number": "singular",
        "form": "დროის",
    }
    path = tmp_path / "variants.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    fst = NounFST.from_csv(path)
    assert fst.generate("დრო", case="genitive") == ("დროის", "დროს", "დროსი")


def test_explicit_variants_are_not_tied_to_a_particular_word():
    fst = NounFST(
        [
            NounEntry(
                "წიგნი",
                "წიგნ",
                "წიგნ",
                "consonant_stable",
                (NounVariant("genitive", "singular", "წიგნისა"),),
            )
        ]
    )
    assert fst.generate("წიგნი", case="genitive") == ("წიგნის", "წიგნისა")
    assert fst.analyze("წიგნისა") == (NounAnalysis("წიგნი", "genitive", "singular"),)
    assert fst.generate("წიგნი", case="genitive", number="plural") == ("წიგნების",)


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        "{}",
        "null",
        "[null]",
        '[{"case":"genitive","number":"dual","form":"დროის"}]',
        '[{"case":"genitive","number":"singular","form":""}]',
        '[{"case":"genitive","number":"singular","form":"დროის","unexpected":1}]',
    ],
)
def test_malformed_variant_data_is_rejected(payload):
    row = ADDED_ENTRIES[2].to_row()
    row["variants"] = payload
    with pytest.raises(ValueError, match="variants"):
        NounEntry.from_row(row)


def test_duplicate_or_untyped_variants_are_rejected():
    variant = NounVariant("genitive", "singular", "დროის")
    with pytest.raises(ValueError, match="Duplicate"):
        NounEntry("დრო", "დრო", "დრო", "vowel_o_stable", (variant, variant))
    with pytest.raises(TypeError, match="NounVariant"):
        NounEntry("დრო", "დრო", "დრო", "vowel_o_stable", ("დროის",))


@pytest.mark.parametrize(
    "lemma,stem,alternate,kind",
    [
        ("ქვეყანა", "ქვეყანა", "ქვეყან", "vowel_a_syncopating_truncating"),
        ("ქვეყანა", "ქვეყანა", "ქვეკნ", "vowel_a_syncopating_truncating"),
        ("ღვინო", "ღვინო", "ღვინო", "vowel_o_truncating"),
        ("ფოტო", "ფოტო", "ფოტ", "vowel_o_stable"),
    ],
)
def test_new_classes_validate_stem_relationships(lemma, stem, alternate, kind):
    with pytest.raises(ValueError):
        NounEntry(lemma, stem, alternate, kind)
