"""Check raw preservation and word/POS indexing on independent small fixtures."""

import csv
import gzip
import hashlib
import json

import pytest

from ufleba_lens.lexicon.importers import (
    import_kaikki,
    import_katag,
    parse_tagging_line,
)


def write_source(tmp_path, entries):
    source = tmp_path / "input.jsonl"
    source.write_bytes(
        b"".join(
            (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
            for entry in entries
        )
    )
    return source


def entry(word, pos, **kwargs):
    return {"word": word, "pos": pos, "lang_code": "ka", "senses": [{}]} | kwargs


def test_raw_records_and_homonyms_are_preserved_while_index_pairs_are_unique(tmp_path):
    entries = [
        entry("ახალი", "adj"),
        entry("მიღება", "noun"),
        entry("მიღება", "verb"),
        entry("მიღება", "noun", etymology_number=2, forms=[{"form": "მიღებით"}]),
    ]
    source = write_source(tmp_path, entries)
    destination = tmp_path / "raw"
    metadata = import_kaikki(source, destination)
    original = source.read_bytes().splitlines(keepends=True)
    with gzip.open(destination / "noun.jsonl.gz", "rb") as stream:
        assert stream.read() == original[1] + original[3]
    with (destination / "headwords.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == metadata["word_pos_pairs"] == 3
    assert metadata["source_records"] == 4
    assert metadata["distinct_words"] == 2
    assert metadata["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert metadata["source_bytes"] == len(source.read_bytes())
    assert next(r for r in rows if r["source_pos"] == "noun")["records"] == "2"
    assert metadata == json.loads((destination / "source.json").read_text())


def test_inflected_alternative_mixed_and_missing_senses_remain_distinguished(tmp_path):
    entries = [
        entry("ნივთი", "noun"),
        entry("ნივთები", "noun", senses=[{"form_of": [{"word": "ნივთი"}]}]),
        entry("ვარიანტი", "noun", senses=[{"alt_of": [{"word": "სიტყვა"}]}]),
        entry("ფორმა", "noun", senses=[{}, {"tags": ["form-of"]}]),
        entry("სხვა", "adj", senses=[]),
    ]
    destination = tmp_path / "raw"
    import_kaikki(write_source(tmp_path, entries), destination)
    with (destination / "headwords.csv").open(encoding="utf-8", newline="") as stream:
        kinds = {row["word"]: row["entry_kind"] for row in csv.DictReader(stream)}
    assert kinds == {
        "ნივთი": "headword_candidate",
        "ნივთები": "inflected_form",
        "ვარიანტი": "alternative_form",
        "ფორმა": "mixed",
        "სხვა": "unclassified",
    }


def test_sense_kinds_are_combined_across_multiple_source_records(tmp_path):
    source = write_source(
        tmp_path,
        [
            entry("ფორმა", "noun"),
            entry("ფორმა", "noun", senses=[{"tags": ["alt-of"]}]),
        ],
    )
    destination = tmp_path / "raw"
    import_kaikki(source, destination)
    with (destination / "headwords.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["entry_kind"] == "mixed"
    assert row["records"] == "2"


@pytest.mark.parametrize(
    "bad_entry",
    [
        {"word": "word", "pos": "noun", "lang_code": "en"},
        entry("ნივთი", "../../escape"),
        entry("", "noun"),
        entry("ნივთი", "noun", senses="bad"),
        [],
    ],
)
def test_invalid_records_fail_with_line_number_and_do_not_publish_partial_data(
    tmp_path, bad_entry
):
    source = write_source(tmp_path, [entry("ნივთი", "noun"), bad_entry])
    destination = tmp_path / "raw"
    with pytest.raises(ValueError, match="Line 2:"):
        import_kaikki(source, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".kaikki-*"))


def test_existing_destination_is_never_overwritten(tmp_path):
    source = write_source(tmp_path, [entry("ნივთი", "noun")])
    destination = tmp_path / "raw"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("existing user data")
    with pytest.raises(FileExistsError):
        import_kaikki(source, destination)
    assert marker.read_text() == "existing user data"


def test_raw_partition_compression_is_reproducible(tmp_path):
    source = write_source(tmp_path, [entry("ნივთი", "noun")])
    first, second = tmp_path / "first", tmp_path / "second"
    import_kaikki(source, first)
    import_kaikki(source, second)
    assert (first / "noun.jsonl.gz").read_bytes() == (
        second / "noun.jsonl.gz"
    ).read_bytes()


def test_empty_source_is_not_published_as_a_lexicon(tmp_path):
    source = write_source(tmp_path, [])
    destination = tmp_path / "raw"
    with pytest.raises(ValueError, match="no Georgian"):
        import_kaikki(source, destination)
    assert not destination.exists()


def test_tagging_line_keeps_all_analyses_and_ignores_only_empty_padding():
    assert parse_tagging_line("სიტყვა\tNSN\tსიტყვა\tJSN\tსიტყვა\n") == (
        ("სიტყვა", "NSN", "სიტყვა"),
        ("სიტყვა", "JSN", "სიტყვა"),
    )
    assert parse_tagging_line("სიტყვა\tNSN\tსიტყვა\t\t\n") == (
        ("სიტყვა", "NSN", "სიტყვა"),
    )


def test_tagging_import_preserves_bytes_and_records_unresolved_licensing(tmp_path):
    source = tmp_path / "tagger.txt"
    raw = "ნივთი\tNSN\tნივთი\t\t\nნივთის\tNSG\tნივთი\t\t\n".encode()
    source.write_bytes(raw)
    destination = tmp_path / "katag"
    metadata = import_katag(source, destination)
    with gzip.open(destination / metadata["raw_file"], "rb") as stream:
        assert stream.read() == raw
    assert metadata["source_lines"] == metadata["source_readings"] == 2
    assert metadata["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert metadata["licence_status"] == "not_declared"


@pytest.mark.parametrize("line", ["სიტყვა\tNSN\n", "სიტყვა\tNSN\t\n", "სიტყვა\t\t\n"])
def test_bad_tagging_input_does_not_publish_a_partial_copy(tmp_path, line):
    source = tmp_path / "tagger.txt"
    source.write_text("ნივთი\tNSN\tნივთი\n" + line, encoding="utf-8")
    destination = tmp_path / "katag"
    with pytest.raises(ValueError, match="Line 2:"):
        import_katag(source, destination)
    assert not destination.exists()
