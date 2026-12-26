"""Raw-source interpretation, citation separation and reproducible imports."""

import gzip
import json

import pytest

from tests.factories import lexical_entry as entry
from tests.factories import prepare_verb_sources as prepare
from tests.factories import tagged_form as form
from ufleba_lens.morphology.verbs.fst import VerbFST
from ufleba_lens.morphology.verbs.lexicon import (
    KATAG_SCREEVES,
    build_verbs,
    collect_verbs,
    kaikki_features,
    katag_features,
)
from ufleba_lens.morphology.verbs.mappings import MasdarMapper


@pytest.mark.parametrize("tag,screeve", KATAG_SCREEVES.items())
def test_all_eleven_source_screeves(tag, screeve):
    f = katag_features(f"V:3S1P:{tag}")
    assert (f.screeve, f.person, f.number) == (screeve, 3, "singular")
    assert (f.object_person, f.object_number, f.object_role) == (1, "plural", "object")
    assert f.inverted is None


def test_omitted_agreement_not_assumed_absent_and_composite_tags_skipped():
    assert katag_features("V:1S:P").object_person is None
    assert katag_features("V:1S:P:XQ") is None
    assert katag_features("V:4S:P") is None


@pytest.mark.parametrize(
    "tags,screeve,mood",
    [
        (["future", "subjunctive"], "future_subjunctive", None),
        (["present", "subjunctive"], "present_subjunctive", None),
        (["aorist", "subjunctive"], "optative", None),
        (["perfect", "subjunctive"], "perfect_subjunctive", None),
        (["imperative"], "unspecified", "imperative"),
    ],
)
def test_kaikki_screeve_normalization(tags, screeve, mood):
    f = kaikki_features([*tags, "second-person", "plural"])
    assert (f.screeve, f.mood) == (screeve, mood)
    assert kaikki_features([*tags, "second-person", "plural", "participle"]) is None


def test_separate_preverb_blocks_keep_their_own_masdars(tmp_path):
    raw, reviews = prepare(
        tmp_path,
        [
            entry(
                "მიღება",
                "noun",
                senses=[{"tags": ["noun-from-verb"], "form_of": [{"word": "მიიღებს"}]}],
            ),
            entry(
                "იღებს",
                "verb",
                forms=[
                    form("აღება", "noun-from-verb", "perfective"),
                    form("აიღებს", "future", "third-person", "singular"),
                    form("აიღო", "aorist", "third-person", "singular"),
                    form("ka-conjugation", "inflection-template"),
                    form("მიღება", "noun-from-verb", "perfective"),
                    form("მიიღებს", "future", "third-person", "singular"),
                    form(
                        "მიიღო",
                        "aorist",
                        "third-person",
                        "singular",
                        "error-unrecognized-form",
                    ),
                ],
            ),
        ],
        mappings=[("იღებს", "მიღება")],
    )
    forms, evidence, *_ = collect_verbs(raw, reviews)
    assert {x.analysis.lemma for x in forms if x.form == "აიღო"} == {"აღება"}
    (reading,) = [x for x in forms if x.form == "მიიღო"]
    assert reading.analysis.lemma == "მიღება"
    assert reading.analysis.evidence == "source_warning"
    assert evidence[(reading.form, reading.analysis)][0]["block"] == 2


def test_build_load_and_unmapped_convention(tmp_path):
    raw, reviews = prepare(tmp_path, [entry("წიგნი", "noun"), entry("წერს", "verb")])
    destination = tmp_path / "built"
    metadata = build_verbs(raw, reviews, destination)
    assert metadata["unmapped_citations"] == 1
    fst = VerbFST.from_directory(destination)
    (a,) = fst.analyze("მივიღე")
    assert (a.lemma, a.lemma_convention, a.lemma_evidence) == (
        "მიიღებს",
        "source_citation",
        "unmapped",
    )
    with gzip.open(destination / "forms.jsonl.gz", "rt", encoding="utf-8") as f:
        row = json.loads(next(f))
    assert row["sources"][0]["source"] == "katag"
    assert metadata["inputs"]
    with pytest.raises(FileExistsError):
        build_verbs(raw, reviews, destination)
    second = tmp_path / "again"
    build_verbs(raw, reviews, second)
    assert (destination / "forms.jsonl.gz").read_bytes() == (
        second / "forms.jsonl.gz"
    ).read_bytes()


def test_masdar_backoff_requires_support_attested_noun_and_unique_target():
    pairs = [
        ("გააბარებს", "გააბარება"),
        ("დაამატებს", "დაამატება"),
        ("დაახატებს", "დაახატება"),
    ]
    nouns = {target for _, target in pairs} | {"დააფასება"}
    mapper = MasdarMapper(pairs, nouns)
    assert mapper.predict("დააფასებს") == ("დააფასება", 3)
    assert mapper.predict("დააჩქარებს") == (None, 0)
    assert MasdarMapper(pairs[:2], nouns).predict("დააფასებს") == (None, 0)
    # A second supported rewrite to a different attested nominal must abstain.
    other = [
        ("გააბარებს", "გააბარებილი"),
        ("დაამატებს", "დაამატებილი"),
        ("დაახატებს", "დაახატებილი"),
    ]
    both = nouns | {target for _, target in other} | {"დააფასებილი"}
    assert MasdarMapper([*pairs, *other], both).predict("დააფასებს") == (None, 0)
