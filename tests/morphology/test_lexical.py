"""Closed-class readings, attributive case rules and raw-source boundaries."""

import json

import pytest

from tests import PROJECT_ROOT
from tests.factories import lexical_entry as entry
from tests.factories import prepare_verb_sources as prepare
from tests.factories import tagged_form as form
from ufleba_lens.morphology.lexical import LexicalFST, build_lexical
from ufleba_lens.morphology.lexical.tags import parse_katag_tag
from ufleba_lens.morphology.models import MorphAnalysis


def test_reviewed_lexical_additions_compile_to_fst_paths_with_sources(tmp_path):
    import gzip

    (tmp_path / "adjectives.json").write_text("[]")
    with gzip.open(tmp_path / "forms.jsonl.gz", "wt") as stream:
        stream.write("")
    reviews = PROJECT_ROOT / "data/fst/lexical_reviews.json"
    fst = LexicalFST.from_directory(tmp_path, reviews=reviews)
    assert fst.generate("კალენდარული", "adjective", case="ergative") == (
        "კალენდარულმა",
    )
    assert fst.analyze("კალენდარულ")
    same = fst.analyze("იმავე")[0]
    assert same.lemma == "იგივე" and same.feature("case") is None
    assert same.evidence == "reviewed" and same.source == "lexical_review"
    other = fst.analyze("რამ")[0]
    assert other.lemma == "რამე" and other.feature("case") == "nominative"
    data = json.loads(reviews.read_text())
    data["forms"][0]["reference"] = ""
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance"):
        LexicalFST.from_directory(tmp_path, reviews=broken)


def test_attributive_adjectives_keep_syncretic_cases_separate():
    fst = LexicalFST(adjectives=["კარგი", "მწვანე"])
    assert {a.feature("case") for a in fst.analyze("კარგი")} == {
        "nominative",
        "genitive",
        "instrumental",
    }
    assert {a.feature("case") for a in fst.analyze("კარგ")} == {"dative", "adverbial"}
    assert fst.generate("კარგი", "adjective", case="ergative") == ("კარგმა",)
    assert fst.generate("კარგი", "adjective", case="dative", number="plural") == ()
    assert fst.generate("მწვანე", "adjective", case="genitive") == ("მწვანე",)
    assert all(a.feature("usage") == "attributive" for a in fst.analyze("კარგი"))


@pytest.mark.parametrize(
    "tag,lemma,expected",
    [
        (
            "PP1SN",
            "მე",
            ("pronoun", {"person": 1, "case": "nominative", "number": "singular"}),
        ),
        ("MCSG", "ორი", ("numeral", {"case": "genitive", "number": "singular"})),
        (
            "JSU",
            "კარგი",
            ("adjective", {"number": "singular", "usage": "attributive_oblique"}),
        ),
        ("NSG", "თბილისი", ("proper_noun", {"case": "genitive", "number": "singular"})),
        ("NSG:II", "თბილისი", None),
        ("NSN", "ნივთი", None),
    ],
)
def test_source_slot_decoding(tag, lemma, expected):
    assert parse_katag_tag(tag, lemma, {"თბილისი"}) == expected


def test_import_retains_irregular_forms_and_participle_adjective_citation(tmp_path):
    raw, _ = prepare(
        tmp_path,
        [
            entry(
                "მე",
                "pron",
                forms=[form("ჩემ", "genitive", "singular", "first-person")],
            ),
            entry("ორი", "num", forms=[form("ორმა", "ergative", "singular")]),
            entry("თბილისი", "name", forms=[form("თბილისის", "genitive", "singular")]),
            entry(
                "დაზიანებული",
                "verb",
                senses=[{"tags": ["participle"], "form_of": [{"word": "აზიანებს"}]}],
                forms=[form("დაზიანებულ", "dative", "singular")],
            ),
        ],
        tagged="თბილისში\tNSD:II\tთბილისი\nჩემ\tPP1SG\tმე\n",
    )
    destination = tmp_path / "lexical"
    metadata = build_lexical(raw, destination)
    fst = LexicalFST.from_directory(destination)
    assert fst.generate("ორი", "numeral", case="ergative") == ("ორმა",)
    assert any(a.lemma == "მე" and a.feature("person") == 1 for a in fst.analyze("ჩემ"))
    assert fst.analyze("თბილისში") == ()
    assert any(
        a.lemma == "თბილისი" and a.part_of_speech == "proper_noun"
        for a in fst.analyze("თბილისის")
    )
    assert any(
        a.lemma == "დაზიანებული" and a.feature("verb_form") == "participle"
        for a in fst.analyze("დაზიანებულ")
    )
    assert all(a.lemma != "აზიანებს" for a in fst.analyze("დაზიანებული"))
    assert metadata["source_metadata"]["katag"]
    assert json.loads((destination / "source.json").read_text())["inputs"]
    with pytest.raises(FileExistsError):
        build_lexical(raw, destination)


def test_source_punctuation_is_escaped_in_both_fst_directions():
    a = MorphAnalysis.create("?", "punctuation")
    fst = LexicalFST([("?", a)])
    assert fst.analyze("?") == (a,)
    assert fst.generate("?", "punctuation") == ("?",)


def test_repeated_personal_table_does_not_lemmatize_me_as_you(tmp_path):
    shared = [
        form("ჩემ", "first-person", "genitive", "singular"),
        form("შენ", "second-person", "genitive", "singular"),
        form("ამის", "proximal", "genitive", "singular"),
    ]
    raw, _ = prepare(
        tmp_path,
        [
            entry("მე", "pron", forms=shared),
            entry("შენ", "pron", forms=shared),
            entry("ეს", "pron", forms=shared),
            entry(
                "თბილისში", "name", head_templates=[{"args": {"2": "proper noun form"}}]
            ),
        ],
        tagged="მივიღე\tV:1S:A\tმიიღებს\n",
    )
    destination = tmp_path / "lexical"
    build_lexical(raw, destination)
    fst = LexicalFST.from_directory(destination)
    assert {a.lemma for a in fst.analyze("ჩემ")} == {"მე"}
    assert {a.lemma for a in fst.analyze("ამის")} == {"ეს"}
    assert fst.analyze("თბილისში") == ()


def test_participle_derivation_requires_an_attested_verbal_noun(tmp_path):
    raw, _ = prepare(
        tmp_path,
        [
            entry(
                "გაყიდვა",
                "noun",
                senses=[{"tags": ["noun-from-verb"], "form_of": [{"word": "გაყიდის"}]}],
            ),
            entry("გაყიდული", "adj"),
            entry("თბილი", "adj"),
        ],
    )
    destination = tmp_path / "lexical"
    build_lexical(raw, destination)
    fst = LexicalFST.from_directory(destination)
    assert fst.attributes[("noun", "გაყიდვა")]["verb_form"] == "verbal_noun"
    assert any(
        a.feature("verb_form") == "participle" and a.evidence == "rule_inferred"
        for a in fst.analyze("გაყიდულ")
    )
    assert all(a.feature("verb_form") is None for a in fst.analyze("თბილი"))


@pytest.mark.parametrize(
    "lemma,adverb,stem,ending",
    [
        ("კარგი", "კარგად", "კარგ", "ად"),
        ("მწვანე", "მწვანედ", "მწვანე", "დ"),
        ("დისტანციური", "დისტანციურად", "დისტანციურ", "ად"),
        ("ელექტრონული", "ელექტრონულად", "ელექტრონულ", "ად"),
    ],
)
def test_shared_adverb_derivation_requires_a_known_adjective(
    lemma, adverb, stem, ending
):
    attested = (
        [(adverb, MorphAnalysis.create(adverb, "adverb"))] if lemma == "კარგი" else []
    )
    fst = LexicalFST(attested, adjectives=[lemma])
    readings = [
        a
        for a in fst.analyze(adverb)
        if a.part_of_speech == "adverb" and a.feature("derived_from") == lemma
    ]
    assert readings and all(a.feature("derived_from") == lemma for a in readings)
    assert fst.generate(adverb, "adverb") == (adverb,)
    (d,) = fst.decompose(adverb, readings[0])
    assert [m.form for m in d.morphemes] == [stem, ending]
    assert fst.analyze("უცნობულად") == ()


def test_ambiguous_adjective_syncope_is_not_regularized_without_evidence():
    fst = LexicalFST(
        [("წითლად", MorphAnalysis.create("წითლად", "adverb"))],
        adjectives=["წითელი", "მაღალი", "მნიშვნელოვანი"],
    )
    assert fst.analyze("წითელად") == ()
    assert fst.analyze("მაღალად") == ()
    assert fst.analyze("მნიშვნელოვანად") == ()
    assert fst.analyze("წითლად")


def test_shared_suffix_states_do_not_leak_derivations_to_ineligible_adjectives():
    fst = LexicalFST(
        [("კარგად", MorphAnalysis.create("კარგად", "adverb"))],
        adjectives=["კარგი", "მაღალი", "გამოსაცხობი"],
    )
    assert fst.analyze("კარგად")
    assert fst.analyze("მაღალად") == ()
    assert fst.analyze("გამოსაცხობად") == ()
    assert fst.generate("მაღალი", "adjective", case="dative") == ("მაღალ",)
    assert fst.generate("გამოსაცხობად", "adverb") == ()
