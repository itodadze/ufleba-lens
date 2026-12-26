"""Verify source-aware combination without forcing POS or lemma equivalences."""

import csv
import gzip
import json

import pytest

from ufleba_lens.lexicon.build import build_lexicon
from ufleba_lens.lexicon.importers import import_kaikki, import_katag


def build(tmp_path, entries, tagged):
    source = tmp_path / "kaikki.jsonl"
    source.write_text(
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries),
        encoding="utf-8",
    )
    tagging = tmp_path / "tagger.txt"
    tagging.write_text(tagged, encoding="utf-8")
    kaikki, katag, combined = (
        tmp_path / "kaikki",
        tmp_path / "katag",
        tmp_path / "combined",
    )
    import_kaikki(source, kaikki)
    import_katag(tagging, katag)
    metadata = build_lexicon(kaikki, katag, combined)
    with gzip.open(combined / "forms.jsonl.gz", "rt", encoding="utf-8") as stream:
        forms = {entry["form"]: entry["readings"] for entry in map(json.loads, stream)}
    with (combined / "lemmas.csv").open(encoding="utf-8", newline="") as stream:
        lemmas = list(csv.DictReader(stream))
    return forms, lemmas, metadata


def entry(word, pos="noun", senses=None):
    return {
        "word": word,
        "pos": pos,
        "lang_code": "ka",
        "senses": [{}] if senses is None else senses,
    }


def test_matching_lemma_pos_groups_sources_but_keeps_source_readings_separate(tmp_path):
    forms, lemmas, metadata = build(
        tmp_path,
        [entry("ნივთი")],
        "ნივთი\tNSN\tნივთი\t\t\nნივთის\tNSG\tნივთი\t\t\n",
    )
    assert len(lemmas) == 1
    assert lemmas[0]["lemma"] == "ნივთი"
    assert lemmas[0]["sources"] == "kaikki|katag"
    assert lemmas[0]["surface_forms"] == "2"
    assert len(forms["ნივთი"]) == 2
    assert {r["lemma_convention"] for r in forms["ნივთი"]} == {
        "wiktionary_headword",
        "katag_source_citation",
    }
    assert forms["ნივთის"][0]["evidence"][0]["label"] == "NSG"
    assert forms["ნივთის"][0]["evidence"][0]["line"] == 2
    assert set(metadata["sources"]) == {"kaikki", "katag"}
    assert metadata["sources"]["katag"]["licence_status"] == "not_declared"


def test_form_links_are_preserved_without_promoting_inflected_headwords(tmp_path):
    forms, lemmas, _ = build(
        tmp_path,
        [entry("ნივთები", senses=[{"form_of": [{"word": "ნივთი"}]}])],
        "ნივთი\tNSN\tნივთი\n",
    )
    assert forms["ნივთები"][0]["lemma"] == "ნივთი"
    assert forms["ნივთები"][0]["evidence"][0]["lemma_relation"] == "form_of"
    assert {r["lemma"] for r in lemmas} == {"ნივთი"}


def test_unknown_form_target_is_not_guessed(tmp_path):
    forms, lemmas, _ = build(
        tmp_path,
        [entry("ფორმა", senses=[{"tags": ["form-of"]}])],
        "ნივთი\tNSN\tნივთი\n",
    )
    assert forms["ფორმა"][0]["lemma"] is None
    assert "ფორმა" not in {r["lemma"] for r in lemmas}


def test_multiple_kaikki_senses_and_targets_keep_their_record_references(tmp_path):
    forms, _, _ = build(
        tmp_path,
        [
            entry(
                "ფორმა", senses=[{}, {"alt_of": [{"word": "ნიმუში"}, {"word": "სახე"}]}]
            )
        ],
        "ნივთი\tNSN\tნივთი\n",
    )
    assert {r["lemma"] for r in forms["ფორმა"]} == {"ფორმა", "ნიმუში", "სახე"}
    assert {e["sense"] for r in forms["ფორმა"] for e in r["evidence"]} == {1, 2}


def test_part_of_speech_ambiguity_survives_combination(tmp_path):
    forms, lemmas, _ = build(
        tmp_path,
        [entry("სიტყვა")],
        "სიტყვა\tNSN\tსიტყვა\tJSN\tსიტყვა\n",
    )
    assert {r["part_of_speech"] for r in forms["სიტყვა"]} == {"noun", "adjective"}
    assert len(lemmas) == 2


def test_finite_citation_and_masdar_are_not_silently_merged(tmp_path):
    forms, lemmas, _ = build(
        tmp_path,
        [entry("გაგზავნა", "verb")],
        "გააგზავნა\tV:3S:A\tგაგზავნის\n",
    )
    assert {r["lemma"] for r in lemmas} == {"გაგზავნა", "გაგზავნის"}
    assert forms["გააგზავნა"][0]["lemma"] == "გაგზავნის"


def test_only_field_edges_and_nfc_are_normalized(tmp_path):
    forms, lemmas, _ = build(
        tmp_path,
        [entry("ნივთი")],
        "  A B  \tNSN\t A B \n",
    )
    assert "A B" in forms and "a b" not in forms
    assert "A B" in {r["lemma"] for r in lemmas}


def test_coarse_and_compound_source_labels_are_mapped_conservatively(tmp_path):
    forms, _, metadata = build(
        tmp_path,
        [entry("თუ", "conj")],
        "სახლში\tNSD:II\tსახლი\nა\tIJ\tა\nში\tII\tში\nსხვა\tZNEW\tსხვა\nნივთები\tNPN\tნივთი\n",
    )
    assert {r["part_of_speech"] for r in forms["თუ"]} == {
        "coordinating_conjunction",
        "subordinating_conjunction",
    }
    assert forms["სახლში"][0]["evidence"][0]["label"] == "NSD:II"
    assert forms["ა"][0]["part_of_speech"] == "interjection"
    assert forms["ში"][0]["part_of_speech"] == "adposition"
    assert forms["ნივთები"][0]["part_of_speech"] == "noun"
    assert forms["სხვა"][0]["part_of_speech"] == "other"
    assert metadata["unmapped_katag_tags"] == ["ZNEW"]


def test_missing_lemmas_and_literal_punctuation_are_distinguished(tmp_path):
    forms, lemmas, _ = build(
        tmp_path,
        [entry("ნივთი")],
        "უცნობი\tNSN\t<unknown>\n?\tYF\t?\n",
    )
    assert forms["უცნობი"][0]["lemma"] is None
    assert forms["?"][0]["lemma"] == "?"
    assert "<unknown>" not in {r["lemma"] for r in lemmas}


def test_builder_refuses_to_overwrite_existing_output(tmp_path):
    destination = tmp_path / "combined"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("user data")
    with pytest.raises(FileExistsError):
        build_lexicon(tmp_path / "missing", tmp_path / "missing", destination)
    assert marker.read_text() == "user data"
