"""Broader noun paradigms, productive inference and source-data hygiene."""

import csv

import pytest

from tests.factories import noun_entry as entry
from tests.factories import prepare_noun_sources as prepare
from tests.factories import tagged_form as form
from ufleba_lens.morphology.nouns.fst import CASES, NounAnalysis, NounEntry, NounFST
from ufleba_lens.morphology.nouns.lexicon import (
    Evidence,
    assess,
    collect_evidence,
    propose_entries,
)
from ufleba_lens.morphology.nouns.suffixes import SuffixModel

PATTERNS = (
    (
        NounEntry("მინდორი", "მინდორ", "მინდვრ", "consonant_alternating"),
        "მინდორი მინდორმა მინდორს მინდვრის მინდვრით მინდვრად მინდორო",
        "მინდვრები მინდვრებმა მინდვრებს მინდვრების მინდვრებით მინდვრებად მინდვრებო",
    ),
    (
        NounEntry("ამბავი", "ამბავ", "ამბ", "consonant_alternating"),
        "ამბავი ამბავმა ამბავს ამბის ამბით ამბად ამბავო",
        "ამბები ამბებმა ამბებს ამბების ამბებით ამბებად ამბებო",
    ),
    (
        NounEntry("მენიუ", "მენიუ", "მენიუ", "vowel_u_stable"),
        "მენიუ მენიუმ მენიუს მენიუს მენიუთი მენიუდ მენიუვ",
        "მენიუები მენიუებმა მენიუებს მენიუების მენიუებით მენიუებად მენიუებო",
    ),
    (
        NounEntry("ტაქსი", "ტაქსი", "ტაქს", "vowel_i_truncating_plural"),
        "ტაქსი ტაქსიმ ტაქსის ტაქსის ტაქსით ტაქსიდ ტაქსი",
        "ტაქსები ტაქსებმა ტაქსებს ტაქსების ტაქსებით ტაქსებად ტაქსებო",
    ),
    (
        NounEntry("კაფე", "კაფე", "კაფე", "vowel_e_stable"),
        "კაფე კაფემ კაფეს კაფეს კაფეთ კაფედ კაფევ",
        "კაფეები კაფეებმა კაფეებს კაფეების კაფეებით კაფეებად კაფეებო",
    ),
    (
        NounEntry("მელა", "მელა", "მელ", "vowel_a_stable_singular"),
        "მელა მელამ მელას მელას მელათი მელად მელავ",
        "მელები მელებმა მელებს მელების მელებით მელებად მელებო",
    ),
    (
        NounEntry("მოყვარე", "მოყვარე", "მოყვრ", "vowel_e_syncopating_truncating"),
        "მოყვარე მოყვარემ მოყვარეს მოყვრის მოყვრით მოყვრად მოყვარევ|მოყვარეო",
        "მოყვრები მოყვრებმა მოყვრებს მოყვრების მოყვრებით მოყვრებად მოყვრებო",
    ),
    (
        NounEntry("ISP", "ISP", "ISP", "foreign_abbreviation"),
        "ISP ISP-მა ISP-ს ISP-ის ISP-ით ISP-ად ISP-ო",
        "ISP-ები ISP-ებმა ISP-ებს ISP-ების ISP-ებით ISP-ებად ISP-ებო",
    ),
)
EXPECTED = [
    (e.lemma, case, number, tuple(sorted(forms.split("|"))))
    for e, singular, plural in PATTERNS
    for number, paradigm in (("singular", singular), ("plural", plural))
    for case, forms in zip(CASES, paradigm.split(), strict=True)
]


@pytest.fixture(scope="module")
def nouns():
    return NounFST([item[0] for item in PATTERNS])


@pytest.mark.parametrize("lemma,case,number,forms", EXPECTED)
def test_new_paradigms_against_independent_forms(nouns, lemma, case, number, forms):
    assert nouns.generate(lemma, case=case, number=number) == forms
    for word in forms:
        assert NounAnalysis(lemma, case, number) in nouns.analyze(word)


def test_plural_only_noun_does_not_invent_a_singular():
    fst = NounFST([NounEntry("არდადეგები", "არდადეგ", "არდადეგ", "plural_only")])
    assert fst.generate("არდადეგები", case="nominative") == ()
    assert fst.generate("არდადეგები", case="genitive", number="plural") == (
        "არდადეგების",
    )
    assert fst.analyze("არდადეგები") == (
        NounAnalysis("არდადეგები", "nominative", "plural"),
    )


def test_extended_forms_have_explicit_generation_and_reverse_analysis():
    fst = NounFST(
        [
            NounEntry(
                "მომხმარებელი", "მომხმარებელ", "მომხმარებლ", "consonant_syncopating"
            )
        ]
    )
    assert fst.generate("მომხმარებელი", case="genitive", number="plural") == (
        "მომხმარებლების",
    )
    assert set(
        fst.generate(
            "მომხმარებელი", case="genitive", number="plural", include_extensions=True
        )
    ) == {
        "მომხმარებლების",
        "მომხმარებლებისა",
        "მომხმარებელთა",
        "მომხმარებლებისაც",
        "მომხმარებელთაც",
    }
    assert fst.analyze("მომხმარებელთა") == (
        NounAnalysis("მომხმარებელი", "genitive", "plural"),
    )
    assert fst.analyze("მომხმარებლისა") == (
        NounAnalysis("მომხმარებელი", "genitive", "singular"),
    )
    assert fst.analyze("მომხმარებელნი") == (
        NounAnalysis("მომხმარებელი", "nominative", "plural"),
    )
    assert fst.analyze("მომხმარებლთა") == ()


def test_verbal_noun_links_do_not_promote_finite_verbs_as_noun_lemmas(tmp_path):
    raw, _, _ = prepare(
        tmp_path,
        [
            entry(
                "მიღება",
                senses=[
                    {
                        "tags": ["form-of", "noun-from-verb", "perfective"],
                        "form_of": [{"word": "მიიღებს"}],
                    }
                ],
            )
        ],
    )
    items = collect_evidence(raw)
    assert "მიღება" in items and "მიიღებს" not in items
    result = assess(items["მიღება"])
    assert result["status"] == "rule_inferred"
    assert NounFST(result["entries"]).generate("მიღება", case="genitive") == (
        "მიღების",
    )


def test_dictionary_plural_headword_field_is_usable_evidence(tmp_path):
    raw, _, _ = prepare(tmp_path, [entry("მეგობარი", [form("მეგობრები", "plural")])])
    result = assess(collect_evidence(raw)["მეგობარი"])
    assert result["status"] == "source_supported"
    assert result["entries"][0].alternate_stem == "მეგობრ"


def test_semantic_plural_only_label_corrects_template_number_with_trace(tmp_path):
    raw, _, _ = prepare(
        tmp_path,
        [
            entry(
                "არდადეგები",
                [form("არდადეგების", "genitive", "singular")],
                senses=[{"tags": ["plural", "plural-only"]}],
            )
        ],
    )
    item = collect_evidence(raw)["არდადეგები"]
    observation = next(o for o in item.observations if o["form"] == "არდადეგების")
    assert (
        observation["number"] == "plural" and observation["source_number"] == "singular"
    )
    assert assess(item)["entries"][0].inflection_class == "plural_only"


@pytest.mark.parametrize(
    "lemma,kind",
    [
        ("ავტორიზება", "vowel_a_truncating"),
        ("დაფიქსირება", "vowel_a_truncating"),
        ("მომგებიანობა", "vowel_a_truncating"),
        ("შოპინგი", "consonant_stable"),
        ("ჩაი", "vowel_i_truncating_plural"),
        ("მენიუ", "vowel_u_stable"),
    ],
)
def test_productive_defaults_are_flagged_inferred(lemma, kind):
    result = assess(
        Evidence(
            lemma,
            observations=[{"form": lemma, "case": "nominative", "number": "singular"}],
        )
    )
    assert result["status"] == "rule_inferred"
    assert result["entries"][0].inflection_class == kind


def test_general_defaults_never_override_a_conflicting_observed_form():
    item = Evidence(
        "საქმე",
        observations=[
            {"form": "სრულიადგანსხვავებული", "case": "genitive", "number": "singular"}
        ],
    )
    assert assess(item)["status"] == "needs_review"


def test_a_single_suspicious_form_cannot_create_an_irregular_paradigm():
    item = Evidence(
        "წიგნი",
        observations=[{"form": "წგნის", "case": "genitive", "number": "singular"}],
    )
    result = assess(item)
    assert result["status"] == "needs_review"
    assert result["reason"] == "insufficient_irregular_stem_evidence"


def test_proper_name_only_source_is_not_defaulted_to_a_common_noun():
    assert assess(Evidence("ნათელა", tags={"proper_name"}))["status"] == "needs_review"


def test_analysis_exposes_inference_provenance(tmp_path):
    row = NounEntry(
        "ავტორიზება", "ავტორიზება", "ავტორიზებ", "vowel_a_truncating"
    ).to_row()
    row["decision"] = "rule_inferred"
    path = tmp_path / "nouns.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    fst = NounFST.from_csv(path)
    assert fst.analyze("ავტორიზების")[0].evidence == "rule_inferred"


def training_entries():
    return [
        NounEntry(word, word[:-1], word[:-3] + word[-2], "consonant_syncopating")
        for word in ("მასწავლებელი", "მომხმარებელი", "გამკეთებელი")
    ]


def test_suffix_model_requires_support_and_reports_its_vote():
    model = SuffixModel(training_entries(), min_support=2)
    prediction, details = model.predict("დამხმარებელი", propose_entries("დამხმარებელი"))
    assert prediction.inflection_class == "consonant_syncopating"
    assert details["support"] == 3 and details["agreement"] == 1


def test_suffix_model_abstains_on_sparse_or_conflicting_votes():
    entries = training_entries()
    stable = NounEntry("ხელსაქმებელი", "ხელსაქმებელ", "ხელსაქმებელ", "consonant_stable")
    model = SuffixModel(entries + [stable], min_support=2)
    assert model.predict("დამხმარებელი", propose_entries("დამხმარებელი"))[0] is None
    assert (
        SuffixModel(entries).predict("დამხმარებელი", propose_entries("დამხმარებელი"))[0]
        is None
    )


def test_suffix_training_deduplicates_identical_lemma_class_pairs():
    entries = training_entries()
    assert SuffixModel(entries + entries).training_entries == 3


@pytest.mark.parametrize(
    "options", [{"min_support": 0}, {"min_agreement": 0}, {"min_agreement": 1.1}]
)
def test_suffix_thresholds_are_validated(options):
    with pytest.raises(ValueError):
        SuffixModel([], **options)


@pytest.mark.parametrize(
    "lemma,stem,form,case,number",
    [
        ("ნივთი", "ნივთ", "ნივთსაც", "dative", "singular"),
        ("ნივთი", "ნივთ", "ნივთისაც", "genitive", "singular"),
        ("შედეგი", "შედეგ", "შედეგადაც", "adverbial", "singular"),
    ],
)
def test_additive_clitic_on_consonant_nouns(lemma, stem, form, case, number):
    fst = NounFST([NounEntry(lemma, stem, stem, "consonant_stable")])
    assert fst.analyze(form) == (NounAnalysis(lemma, case, number),)
    assert form in fst.generate(
        lemma, case=case, number=number, include_extensions=True
    )
    assert fst.analyze(stem + "სც") == ()


@pytest.mark.parametrize(
    "lemma,form,case,number",
    [
        ("ვადა", "ვადაც", "nominative", "singular"),
        ("კომპანია", "კომპანიებსაც", "dative", "plural"),
        ("მიწოდება", "მიწოდებისას", "dative", "singular"),
        ("გადახდა", "გადახდისას", "dative", "singular"),
        ("მიჩნევა", "მიჩნევისას", "dative", "singular"),
    ],
)
def test_vowel_noun_clitics_and_temporal_nominals(lemma, form, case, number):
    fst = NounFST([NounEntry(lemma, lemma, lemma[:-1], "vowel_a_truncating")])
    assert NounAnalysis(lemma, case, number) in fst.analyze(form)
    assert form in fst.generate(
        lemma, case=case, number=number, include_extensions=True
    )


def test_distinct_dictionary_paradigms_preserve_homonyms_automatically(tmp_path):
    raw, _, _ = prepare(
        tmp_path,
        [
            entry(
                "წელი",
                [
                    form("წელის", "genitive", "singular"),
                    form("წელები", "nominative", "plural"),
                ],
            ),
            entry(
                "წელი",
                [
                    form("წლის", "genitive", "singular"),
                    form("წლები", "nominative", "plural"),
                ],
            ),
        ],
    )
    result = assess(collect_evidence(raw)["წელი"])
    assert result["status"] == "source_supported"
    assert result["reason"] == "distinct_source_paradigms_preserved"
    assert NounFST(result["entries"]).generate("წელი", case="genitive") == (
        "წელის",
        "წლის",
    )


def test_preserved_source_spelling_is_flagged_in_analysis():
    row = NounEntry("პლათფორმა", "პლათფორმა", "პლათფორმ", "vowel_a_truncating").to_row()
    row["decision"] = "source_spelling_variant"
    result = NounFST([NounEntry.from_row(row)]).analyze("პლათფორმების")
    assert result[0].evidence == "source_spelling_variant"
