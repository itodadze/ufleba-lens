"""Verify conservative promotion, source filtering and explicit review decisions."""

import csv
import gzip
import json

import pytest

from tests import PROJECT_ROOT
from tests.factories import noun_entry as entry
from tests.factories import prepare_noun_sources as prepare
from tests.factories import tagged_form as form
from ufleba_lens.morphology.nouns.fst import (
    NounAnalysis,
    NounEntry,
    NounFST,
    NounVariant,
)
from ufleba_lens.morphology.nouns.lexicon import (
    Evidence,
    assess,
    build_noun_lexicon,
    collect_evidence,
)


def evidence(lemma, genitive, plural, extra=()):
    forms = [(form, "genitive", "singular") for form in genitive]
    forms += [(form, "nominative", "plural") for form in plural]
    forms += list(extra)
    return Evidence(
        lemma,
        sources={"kaikki"},
        observations=[
            {"form": form, "case": case, "number": number}
            for form, case, number in forms
        ],
    )


@pytest.mark.parametrize(
    "lemma,genitive,plural,kind,alternate",
    [
        ("წიგნი", "წიგნის", "წიგნები", "consonant_stable", "წიგნ"),
        ("მეგობარი", "მეგობრის", "მეგობრები", "consonant_syncopating", "მეგობრ"),
        ("მყიდველი", "მყიდველის", "მყიდველები", "consonant_stable", "მყიდველ"),
        ("შეკვეთა", "შეკვეთის", "შეკვეთები", "vowel_a_truncating", "შეკვეთ"),
        ("მხარე", "მხარის", "მხარეები", "vowel_e_truncating", "მხარ"),
        ("ფოტო", "ფოტოს", "ფოტოები", "vowel_o_stable", "ფოტო"),
    ],
)
def test_diagnostic_forms_support_a_unique_pattern(
    lemma, genitive, plural, kind, alternate
):
    result = assess(evidence(lemma, [genitive], [plural]))
    assert result["status"] == "source_supported"
    assert len(result["entries"]) == 1
    assert result["entries"][0].inflection_class == kind
    assert result["entries"][0].alternate_stem == alternate


@pytest.mark.parametrize(
    "genitive,plural", [([], []), (["წიგნის"], []), ([], ["წიგნები"])]
)
def test_partial_evidence_and_productive_defaults_are_distinguished(genitive, plural):
    result = assess(evidence("წიგნი", genitive, plural))
    assert result["status"] == (
        "source_supported" if genitive or plural else "rule_inferred"
    )


def test_conflicting_case_blocks_otherwise_matching_diagnostics():
    result = assess(
        evidence(
            "წიგნი", ["წიგნის"], ["წიგნები"], [("წგნით", "instrumental", "singular")]
        )
    )
    assert result["status"] == "needs_review"
    assert result["reason"] == "conflicting_or_unsupported_forms"


def test_known_emphatic_variants_are_supported_in_analysis():
    result = assess(
        evidence(
            "წიგნი",
            ["წიგნის", "წიგნისა"],
            ["წიგნები"],
            [("წიგნებსა", "dative", "plural")],
        )
    )
    assert result["status"] == "source_supported"
    fst = NounFST(result["entries"])
    assert fst.analyze("წიგნისა") == (NounAnalysis("წიგნი", "genitive", "singular"),)


def test_merged_homonym_paradigms_require_explicit_review():
    result = assess(evidence("წელი", ["წელის", "წლის"], ["წელები", "წლები"]))
    assert result["status"] == "needs_review"
    assert {entry.inflection_class for entry in result["proposals"]} == {
        "consonant_stable",
        "consonant_syncopating",
    }


@pytest.mark.parametrize("lemma", ["კაფე-ბარი", "ორი სიტყვა"])
def test_unsupported_spelling_or_classes_stay_pending(lemma):
    result = assess(evidence(lemma, [], []))
    assert result["status"] == "needs_review"
    assert result["reason"] == "outside_supported_classes_or_spelling"


def test_combined_syncope_and_truncation_has_its_own_supported_class():
    result = assess(evidence("ქვეყანა", ["ქვეყნის"], ["ქვეყნები"]))
    assert result["status"] == "source_supported"
    assert result["entries"][0].inflection_class == "vowel_a_syncopating_truncating"
    assert result["entries"][0].alternate_stem == "ქვეყნ"


def test_exceptional_o_truncation_preserves_the_plural_stem():
    result = assess(evidence("ღვინო", ["ღვინის"], ["ღვინოები"]))
    assert result["status"] == "source_supported"
    assert result["entries"][0].inflection_class == "vowel_o_truncating"


def test_lexical_variants_are_not_invented_during_automatic_proposals():
    result = assess(evidence("დრო", ["დროს", "დროის"], ["დროები"]))
    assert result["status"] == "needs_review"
    assert all(not entry.variants for entry in result["proposals"])


def test_raw_readers_filter_non_basic_forms_and_preserve_references(tmp_path):
    raw, _, _ = prepare(
        tmp_path,
        [
            entry(
                "წიგნი",
                [
                    form("წიგნის", "genitive", "singular"),
                    form("წიგნები", "nominative", "plural"),
                    form("წიგნნი", "archaic", "nominative", "plural"),
                    form("წიგნისთვის", "genitive", "singular", "for-position"),
                    form("cigni", "romanization"),
                ],
            )
        ],
        "წიგნი\tNSN\tწიგნი\nწიგნში\tNSD:II\tწიგნი\nწიგნები\tNPN\tწიგნი\n",
    )
    item = collect_evidence(raw)["წიგნი"]
    assert item.sources == {"kaikki", "katag"}
    assert {o["form"] for o in item.observations} == {"წიგნი", "წიგნის", "წიგნები"}
    reference = next(o for o in item.observations if o["form"] == "წიგნის")
    assert (
        reference["source"],
        reference["raw_file"],
        reference["line"],
        reference["item"],
    ) == ("kaikki", "noun.jsonl.gz", 1, 1)
    plural = next(o for o in item.observations if o.get("tag") == "NPN")
    assert plural["number"] == "plural"


def test_form_of_records_contribute_to_their_lemma_not_a_spurious_base(tmp_path):
    raw, _, _ = prepare(
        tmp_path,
        [
            entry(
                "წიგნის",
                senses=[
                    {
                        "tags": ["form-of", "genitive", "singular"],
                        "form_of": [{"word": "წიგნი"}],
                    }
                ],
            )
        ],
    )
    items = collect_evidence(raw)
    assert "წიგნის" not in items
    assert "წიგნის" in items["წიგნი"].cells()[("genitive", "singular")]


def test_disagreement_between_sources_is_not_silently_overwritten(tmp_path):
    raw, _, _ = prepare(
        tmp_path,
        [
            entry(
                "წიგნი",
                [
                    form("წიგნის", "genitive", "singular"),
                    form("წიგნები", "nominative", "plural"),
                ],
            )
        ],
        "წგნის\tNSG\tწიგნი\n",
    )
    assert assess(collect_evidence(raw)["წიგნი"])["status"] == "needs_review"


def test_builder_separates_accepted_entries_queue_and_review_provenance(tmp_path):
    inputs = prepare(
        tmp_path,
        [
            entry(
                "წიგნი",
                [
                    form("წიგნის", "genitive", "singular"),
                    form("წიგნები", "nominative", "plural"),
                ],
            ),
            entry("ქვეყანა"),
        ],
        seed="ფოტო,ფოტო,ფოტო,vowel_o_stable\n",
        reviews="ქვეყანა,,,,defer,Combined change is unsupported,grammar-reference\n",
    )
    destination = tmp_path / "expanded"
    metadata = build_noun_lexicon(*inputs, destination)
    assert metadata["accepted_entries"] == 2
    assert metadata["entries_by_decision"] == {"source_supported": 1, "seed_review": 1}
    fst = NounFST.from_csv(destination / "nouns.csv")
    assert fst.analyze("წიგნის") == (NounAnalysis("წიგნი", "genitive", "singular"),)
    assert fst.analyze("ქვეყნის") == ()
    with (destination / "review_queue.csv").open(encoding="utf-8") as stream:
        queued = list(csv.DictReader(stream))
    assert [row["lemma"] for row in queued] == ["ქვეყანა"]
    assert queued[0]["reason"] == "explicit_review_deferral"
    assert metadata["sources"]["katag"]["licence_status"] == "not_declared"


def test_manual_review_resolves_a_conflict_without_erasing_automatic_assessment(
    tmp_path,
):
    inputs = prepare(
        tmp_path,
        tagged="წგნის\tNSG\tწიგნი\n",
        reviews="წიგნი,წიგნ,წიგნ,consonant_stable,accept,Reviewed stable stem,source-reference\n",
    )
    destination = tmp_path / "expanded"
    metadata = build_noun_lexicon(*inputs, destination)
    assert metadata["entries_by_decision"] == {"manual_review": 1}
    with gzip.open(
        destination / "proposals.jsonl.gz", "rt", encoding="utf-8"
    ) as stream:
        record = json.loads(next(stream))
    assert record["automatic_assessment"]["status"] == "needs_review"
    assert "წგნის" in {item["form"] for item in record["observations"]}
    assert record["reviews"][0]["note"] == "Reviewed stable stem"


def test_manual_review_can_preserve_two_homonym_patterns(tmp_path):
    inputs = prepare(
        tmp_path,
        reviews=(
            "წელი,წელ,წლ,consonant_syncopating,accept,Year sense,source-one\n"
            "წელი,წელ,წელ,consonant_stable,accept,Waist sense,source-two\n"
        ),
    )
    destination = tmp_path / "expanded"
    metadata = build_noun_lexicon(*inputs, destination)
    assert metadata["entries_by_decision"]["manual_review"] == 2
    fst = NounFST.from_csv(destination / "nouns.csv")
    assert fst.generate("წელი", case="genitive") == ("წელის", "წლის")


def test_review_variants_survive_expansion_into_the_compiled_fst(tmp_path):
    inputs = prepare(tmp_path)
    entry = NounEntry(
        "დრო",
        "დრო",
        "დრო",
        "vowel_o_stable",
        (NounVariant("genitive", "singular", "დროის"),),
    )
    row = {
        **entry.to_row(),
        "decision": "accept",
        "note": "Reviewed additional genitive",
        "reference": "source-reference",
    }
    with inputs[2].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    destination = tmp_path / "expanded"
    build_noun_lexicon(*inputs, destination)
    fst = NounFST.from_csv(destination / "nouns.csv")
    assert fst.generate("დრო", case="genitive") == ("დროის", "დროს")
    assert fst.analyze("დროის") == (NounAnalysis("დრო", "genitive", "singular"),)
    with gzip.open(
        destination / "proposals.jsonl.gz", "rt", encoding="utf-8"
    ) as stream:
        records = {r["lemma"]: r for r in map(json.loads, stream)}
    assert records["დრო"]["accepted_entries"][0]["variants"] == [
        {"case": "genitive", "number": "singular", "form": "დროის"}
    ]


def test_repeated_builds_are_byte_identical(tmp_path):
    inputs = prepare(tmp_path)
    outputs = [tmp_path / "one", tmp_path / "two"]
    for destination in outputs:
        build_noun_lexicon(*inputs, destination)
    for name in ("nouns.csv", "review_queue.csv", "proposals.jsonl.gz", "source.json"):
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes()


def test_existing_output_is_never_overwritten(tmp_path):
    destination = tmp_path / "keep"
    destination.mkdir()
    marker = destination / "user.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        build_noun_lexicon(tmp_path, tmp_path, tmp_path, destination)
    assert marker.read_text() == "keep"


@pytest.mark.parametrize(
    "review",
    [
        "წიგნი,წიგნ,წიგნ,consonant_stable,accept,,reference\n",
        "წიგნი,წიგნ,წიგნ,consonant_stable,accept,note,\n",
        "წიგნი,წიგნ,წიგნ,unknown,accept,note,reference\n",
        "წიგნი,წიგნ,წიგნ,consonant_stable,maybe,note,reference\n",
    ],
)
def test_invalid_review_cannot_publish_output(tmp_path, review):
    inputs = prepare(tmp_path, reviews=review)
    destination = tmp_path / "expanded"
    with pytest.raises(ValueError):
        build_noun_lexicon(*inputs, destination)
    assert not destination.exists()


def test_seed_entries_cannot_be_silently_overridden_by_reviews(tmp_path):
    inputs = prepare(
        tmp_path,
        seed="წიგნი,წიგნ,წიგნ,consonant_stable\n",
        reviews="წიგნი,,,,defer,note,reference\n",
    )
    with pytest.raises(ValueError, match="curated seed"):
        build_noun_lexicon(*inputs, tmp_path / "expanded")


def test_katag_raw_filename_must_stay_within_source_directory(tmp_path):
    raw, _, _ = prepare(tmp_path)
    path = raw / "katag/source.json"
    manifest = json.loads(path.read_text())
    manifest["raw_file"] = "../outside.tsv.gz"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="filename"):
        collect_evidence(raw)


@pytest.fixture(scope="module")
def reviewed_nouns():
    path = PROJECT_ROOT / "data/fst/reviews.csv"
    with path.open(encoding="utf-8") as stream:
        accepted = [
            row for row in csv.DictReader(stream) if row["decision"] == "accept"
        ]
    # The loader reads lexical fields/variants; other review fields are optional.
    return NounFST([NounEntry.from_row(row) for row in accepted])


@pytest.mark.parametrize(
    "form,lemma,case,number",
    [
        ("მომსახურების", "მომსახურება", "genitive", "singular"),
        ("მიწოდებები", "მიწოდება", "nominative", "plural"),
        ("გარანტიები", "გარანტია", "nominative", "plural"),
        ("ინფორმაციის", "ინფორმაცია", "genitive", "singular"),
        ("უფლებები", "უფლება", "nominative", "plural"),
        ("მონაცემების", "მონაცემი", "genitive", "plural"),
        ("გაყიდვების", "გაყიდვა", "genitive", "plural"),
        ("თვემ", "თვე", "ergative", "singular"),
        ("საქმემ", "საქმე", "ergative", "singular"),
        ("წლის", "წელი", "genitive", "singular"),
        ("წელის", "წელი", "genitive", "singular"),
        ("ქვეყნის", "ქვეყანა", "genitive", "singular"),
        ("ქვეყნად", "ქვეყანა", "adverbial", "singular"),
        ("ქვეყნები", "ქვეყანა", "nominative", "plural"),
        ("ღვინის", "ღვინო", "genitive", "singular"),
        ("ღვინით", "ღვინო", "instrumental", "singular"),
        ("ღვინოები", "ღვინო", "nominative", "plural"),
        ("დროის", "დრო", "genitive", "singular"),
        ("დროსი", "დრო", "genitive", "singular"),
        ("დროით", "დრო", "instrumental", "singular"),
    ],
)
def test_reviewed_domain_forms(reviewed_nouns, form, lemma, case, number):
    assert NounAnalysis(lemma, case, number) in reviewed_nouns.analyze(form)


@pytest.mark.parametrize(
    "form",
    [
        "ინფომაციას",
        "თვემა",
        "საქმემა",
        "ძალამა",
        "კანონმდებლობლობისა",
    ],
)
def test_review_does_not_adopt_source_errors(reviewed_nouns, form):
    assert reviewed_nouns.analyze(form) == ()
