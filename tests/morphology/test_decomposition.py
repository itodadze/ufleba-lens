"""Independent Georgian segment expectations and exact-surface round trips."""

import pytest

from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.models import Decomposition, Morpheme
from ufleba_lens.morphology.nouns.fst import NounEntry, NounFST, NounVariant
from ufleba_lens.morphology.verbs.fst import (
    VerbAnalysis,
    VerbFeatures,
    VerbForm,
    VerbFST,
    VerbRule,
)


def forms(decomposition):
    return [m.form for m in decomposition.morphemes]


@pytest.mark.parametrize(
    "word,lemma,case,number,expected",
    [
        ("ნივთების", "ნივთი", "genitive", "plural", ["ნივთ", "ებ", "ის"]),
        ("ნივთმა", "ნივთი", "ergative", "singular", ["ნივთ", "მა"]),
        ("რეკლამის", "რეკლამა", "genitive", "singular", ["რეკლამ", "ის"]),
        ("ფოტო", "ფოტო", "nominative", "singular", ["ფოტო"]),
        ("ნივთთა", "ნივთი", "genitive", "plural", ["ნივთ", "თა"]),
        ("ნივთისა", "ნივთი", "genitive", "singular", ["ნივთ", "ის", "ა"]),
        ("ნივთიც", "ნივთი", "nominative", "singular", ["ნივთ", "ი", "ც"]),
    ],
)
def test_noun_breakdowns(analyzer, word, lemma, case, number, expected):
    readings = [
        a
        for a in analyzer.analyze_word(word, part_of_speech="noun")
        if a.lemma == lemma
        and a.feature("case") == case
        and a.feature("number") == number
    ]
    assert readings
    assert any(forms(d) == expected for a in readings for d in a.decompositions)
    assert all(d.surface == word for a in readings for d in a.decompositions)


def test_case_syncretism_keeps_both_meanings_of_the_same_suffix(analyzer):
    readings = analyzer.analyze_word("ფოტოს", part_of_speech="noun")
    assert {a.feature("case") for a in readings} == {"dative", "genitive"}
    for a in readings:
        assert any(
            d.morphemes[-1].function == a.feature("case") for d in a.decompositions
        )


def test_changed_stem_and_foreign_linker_are_explicit():
    fst = NounFST(
        [
            NounEntry("მეგობარი", "მეგობარ", "მეგობრ", "consonant_syncopating"),
            NounEntry("ISP", "ISP", "ISP", "foreign_abbreviation"),
        ]
    )
    (reading,) = fst.analyze("მეგობრების")
    (d,) = fst.decompose("მეგობრების", reading)
    assert forms(d) == ["მეგობრ", "ებ", "ის"]
    assert d.morphemes[0].underlying == "მეგობარ"
    (reading,) = fst.analyze("ISP-ის")
    (d,) = fst.decompose("ISP-ის", reading)
    assert forms(d) == ["ISP", "-", "ის"]


def test_a_lexical_variant_is_not_heuristically_split(analyzer):
    nouns = NounFST(
        [
            NounEntry(
                "დრო",
                "დრო",
                "დრო",
                "vowel_o_stable",
                (NounVariant("genitive", "singular", "დროის"),),
            )
        ]
    )
    system = MorphologyAnalyzer(nouns, analyzer.verbs, analyzer.lexical)
    (a,) = system.analyze_word("დროის")
    assert a.lemma == "დრო"
    assert a.decomposition_status == "unavailable"
    assert a.decompositions == ()


@pytest.mark.parametrize(
    "rule,word,expected",
    [
        (
            VerbRule("მიღება", "მიიღებს", "aorist", "მი", "იღ", "v_e_o_es"),
            "მივიღე",
            ["მი", "ვ", "იღ", "ე"],
        ),
        (
            VerbRule("მიღება", "მიიღებს", "future", "მი", "იღებ", "v_s_en"),
            "მივიღებ",
            ["მი", "ვ", "იღებ"],
        ),
        (
            VerbRule(
                "გამოგზავნა",
                "გამოგიგზავნის",
                "future",
                "გამო",
                "გიგზავნ",
                "first_to_second_i",
                object_person=2,
                object_role="indirect_object",
            ),
            "გამოგიგზავნით",
            ["გამო", "გ", "იგზავნ", "ი", "თ"],
        ),
        (
            VerbRule(
                "გამოგზავნა",
                "გამოგვიგზავნის",
                "optative",
                "გამო",
                "გვიგზავნ",
                "to_first_o",
                object_person=1,
                object_number="plural",
                object_role="indirect_object",
            ),
            "გამოგვიგზავნოთ",
            ["გამო", "გვ", "იგზავნ", "ოთ"],
        ),
    ],
)
def test_verb_rules_expose_their_actual_stems_and_affixes(
    analyzer, rule, word, expected
):
    system = MorphologyAnalyzer(analyzer.nouns, VerbFST(rules=[rule]), analyzer.lexical)
    readings = system.analyze_word(word)
    assert readings
    assert all(any(forms(d) == expected for d in a.decompositions) for a in readings)
    assert all(d.surface == word for a in readings for d in a.decompositions)
    if word == "გამოგიგზავნით":
        assert len(readings) == 3  # A split does not resolve correlated agreement.


def test_irregular_verb_remains_a_lexical_reading(analyzer):
    irregular = VerbForm(
        "შემიძლია",
        VerbAnalysis(
            "შეძლება",
            "verbal_noun",
            "შეეძლება",
            VerbFeatures("present", 1, "singular", inverted=True),
        ),
    )
    system = MorphologyAnalyzer(analyzer.nouns, VerbFST([irregular]), analyzer.lexical)
    readings = system.analyze_word("შემიძლია")
    assert readings
    assert all(a.decomposition_status == "unavailable" for a in readings)


@pytest.mark.parametrize(
    "word,underlying,surface",
    [
        ("ნივთში", "ს", ""),
        ("ნივთიდან", "ით", "ი"),
        ("ნივთამდე", "ად", "ა"),
    ],
)
def test_bound_endings_preserve_known_underlying_case_markers(
    analyzer, word, underlying, surface
):
    readings = [a for a in analyzer.analyze_word(word) if a.feature("postposition")]
    assert readings
    assert any(
        m.form == surface and m.underlying == underlying
        for a in readings
        for d in a.decompositions
        for m in d.morphemes
    )
    assert all(d.surface == word for a in readings for d in a.decompositions)


def test_nested_suffixes_and_opaque_pronoun_host(analyzer):
    word = "ნივთშიცაა"
    readings = [
        a
        for a in analyzer.analyze_word(word)
        if a.feature("postposition")
        and a.feature("clitic")
        and a.feature("copula_person")
    ]
    assert readings and all(a.decomposition_status == "complete" for a in readings)
    assert all(d.surface == word for a in readings for d in a.decompositions)
    pronouns = [
        a for a in analyzer.analyze_word("ჩემთვის") if a.feature("postposition")
    ]
    assert pronouns and all(a.decomposition_status == "partial" for a in pronouns)
    assert all(
        d.morphemes[0].kind == "lexical_form"
        for a in pronouns
        for d in a.decompositions
    )


def test_json_exports_linguistic_functions_and_exception_status(analyzer):
    (a,) = analyzer.analyze_word("ნივთების")
    data = a.to_dict()
    assert data["decomposition_status"] == "complete"
    assert [m["function"] for m in data["decompositions"][0]["morphemes"]] == [
        "nominal_stem",
        "plural",
        "genitive",
    ]
    assert (
        analyzer.analyze_word("!")[0].to_dict()["decomposition_status"]
        == "not_applicable"
    )


def test_adjective_shared_case_rule_is_explained(analyzer):
    readings = [
        a
        for a in analyzer.analyze_word("კარგმა")
        if a.feature("usage") == "attributive"
    ]
    assert readings
    assert any(forms(d) == ["კარგ", "მა"] for a in readings for d in a.decompositions)


def test_malformed_morphemes_are_rejected():
    with pytest.raises(ValueError):
        Morpheme("", "stem", "nominal_stem")
    with pytest.raises(ValueError):
        Morpheme("ის", "guess", "genitive")
    with pytest.raises(ValueError):
        Decomposition((), "unknown")
