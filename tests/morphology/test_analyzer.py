"""Composition with restored lookup forms must preserve the original surface."""

import pytest


@pytest.mark.parametrize(
    "word,lemma,case,suffix",
    [
        ("ნივთში", "ნივთი", "dative", "ში"),
        ("ნივთზე", "ნივთი", "dative", "ზე"),
        ("ნივთთან", "ნივთი", "dative", "თან"),
        ("რეკლამასთან", "რეკლამა", "dative", "თან"),
        ("ნივთისთვის", "ნივთი", "genitive", "თვის"),
        ("ნივთისგან", "ნივთი", "genitive", "გან"),
        ("ნივთისკენ", "ნივთი", "genitive", "კენ"),
        ("ნივთიდან", "ნივთი", "instrumental", "დან"),
        ("ფოტოდან", "ფოტო", "instrumental", "დან"),
        ("ნივთამდე", "ნივთი", "adverbial", "მდე"),
        ("ჩემთვის", "მე", "genitive", "თვის"),
    ],
)
def test_evidenced_postposition_attachment(analyzer, word, lemma, case, suffix):
    readings = [
        a
        for a in analyzer.analyze_word(word)
        if a.lemma == lemma and a.feature("postposition") == suffix
    ]
    assert readings
    assert any(a.feature("case") == case for a in readings)
    assert all("".join(c.form for c in a.components) == word for a in readings)
    if lemma != "მე":
        assert word in analyzer.generate(
            lemma, "noun", number="singular", postposition=suffix
        )


@pytest.mark.parametrize(
    "word", ["ვალდებულია", "კარგიცაა", "ნივთშიც", "ნივთშია", "ნივთშიცაა"]
)
def test_bound_copula_and_clitic_composition(analyzer, word):
    readings = [a for a in analyzer.analyze_word(word) if a.components]
    assert readings
    assert all("".join(c.form for c in a.components) == word for a in readings)
    if word.endswith("ა"):
        assert any(a.feature("copula_person") == 3 for a in readings)
    if "ც" in word:
        assert any(a.feature("clitic") == "additive" for a in readings)
    if word == "ნივთშიცაა":
        assert any(
            a.feature("postposition") == "ში"
            and a.feature("clitic") == "additive"
            and a.feature("copula_person") == 3
            for a in readings
        )


def test_generation_of_composed_forms_and_disagreeing_case(analyzer):
    assert analyzer.generate(
        "ნივთი", "noun", number="singular", postposition="ში", clitic=True, copula=True
    ) == ("ნივთშიცაა",)
    with pytest.raises(ValueError, match="disagree"):
        analyzer.generate(
            "ნივთი", "noun", number="singular", case="nominative", postposition="ში"
        )
    assert analyzer.analyze_word("გამოგონილრაღაცაში") == ()


def test_common_verb_features_and_known_feature_filters(analyzer):
    (a,) = analyzer.analyze_word("მივიღებ", part_of_speech="verb")
    assert a.lemma == "მიღება" and a.feature("person") == 1
    assert a.feature("verb_form") == "finite"
    assert a.feature("object_person") is None
    assert analyzer.analyze_word("მივიღებ", person=2) == ()
    assert analyzer.analyze_word("მივიღებ", part_of_speech="noun") == ()


def test_text_offsets_unicode_and_unknown_tokens(analyzer):
    text = "მე ნივთშია! 14.5% უცნობი"
    tokens = analyzer.analyze_text(text)
    assert [t["form"] for t in tokens] == ["მე", "ნივთშია", "!", "14.5%", "უცნობი"]
    assert all(text[t["start"] : t["end"]] == t["form"] for t in tokens)
    assert tokens[-1]["analyses"] == []
    assert tokens[2]["analyses"][0]["part_of_speech"] == "punctuation"
    assert tokens[3]["analyses"][0]["lemma"] == "14.5%"


def test_empty_or_invalid_input(analyzer):
    assert analyzer.analyze_word("") == ()
    assert analyzer.analyze_word("ორი სიტყვა") == ()
    with pytest.raises(TypeError):
        analyzer.analyze_word(None)


@pytest.mark.parametrize(
    "word,lemma,case",
    [
        ("40.3%-ით", "40.3%", "instrumental"),
        ("2021-ის", "2021", "genitive"),
        ("2018-2020", "2018-2020", None),
    ],
)
def test_numeric_spelling_is_preserved_and_bare_case_not_guessed(
    analyzer, word, lemma, case
):
    readings = analyzer.analyze_word(word, part_of_speech="numeral")
    assert any(a.lemma == lemma and a.feature("case") == case for a in readings)
    assert analyzer.analyze_text(word)[0]["form"] == word
