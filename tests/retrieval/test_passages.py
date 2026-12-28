"""Provenance, quote fidelity and corruption checks for search evidence."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.corpus import load_corpus
from ufleba_lens.retrieval.passages import (
    TOPICS,
    PassageError,
    load_passages,
    main,
    validate_passages,
)

DATA = PROJECT_ROOT / "data/retrieval/passages.json"
CORPUS = PROJECT_ROOT / "data/corpus/annotated.json"


@pytest.fixture
def book():
    return json.loads(DATA.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS)


def test_expanded_collection_has_distinct_sourced_legal_and_research_passages():
    passages = load_passages(DATA, corpus_path=CORPUS)
    assert len(passages) == len({p.id for p in passages}) == 42
    assert len({p.text for p in passages}) == 42
    assert len({p.source.id for p in passages}) == 17
    assert len({p.source.url for p in passages}) == 16
    assert {p.topic for p in passages} == TOPICS
    sentence_ids = [sid for p in passages for sid in p.corpus_sentence_ids]
    assert len(sentence_ids) == len(set(sentence_ids)) == 52
    assert all(p.text.endswith(".") and "?" not in p.text for p in passages)
    assert all(p.source_locations and p.context for p in passages)


def test_text_and_citations_are_tied_to_the_original_sentences(corpus):
    passages = load_passages(DATA, corpus_path=CORPUS)
    sentences = {s["id"]: s for s in corpus["sentences"]}
    for passage in passages:
        original = [sentences[sid] for sid in passage.corpus_sentence_ids]
        assert passage.text == " ".join(s["text"] for s in original)
        assert all(s["source"]["url"] == passage.source.url for s in original)
        assert all(
            s["source"]["collected_on"] == passage.source.collected_on for s in original
        )


def test_withdrawal_clock_and_guarantee_evidence_stay_in_context():
    passages = {p.id: p for p in load_passages(DATA, corpus_path=CORPUS)}
    # I23 alone says "the period" without identifying which period.
    assert passages["P006"].corpus_sentence_ids == ("I29", "I23")
    assert "14 დღის" in passages["P006"].text
    assert "ვადის ათვლა" in passages["P006"].text
    assert passages["P004"].corpus_sentence_ids == ("I16", "I11")
    assert passages["P001"].corpus_sentence_ids == ("I01", "I02", "I03")
    assert "withdrawal notice" in passages["P007"].context
    assert "direct-marketing" in passages["P019"].context


def test_research_preserves_sample_scope_and_original_license_uncertainty():
    passages = {p.id: p for p in load_passages(DATA, corpus_path=CORPUS)}
    assert passages["P037"].source.kind == passages["P041"].source.kind == "research"
    assert "385" in passages["P037"].context and "Tbilisi" in passages["P041"].context
    assert passages["P037"].source.url == passages["P041"].source.url
    assert passages["P037"].source.license == "CC BY 4.0"
    assert passages["P041"].source.license is None


def test_research_cannot_be_silently_relabelled_as_legal_evidence(book, corpus):
    source = next(s for s in book["sources"] if s["id"] == "CLOTHING_STUDY")
    source["kind"] = "law"
    with pytest.raises(PassageError, match="research source kind"):
        validate_passages(book, corpus)


def test_loading_and_validation_do_not_change_input_data(book, corpus):
    before = deepcopy((book, corpus))
    validate_passages(book, corpus)
    assert (book, corpus) == before
    passage = load_passages(DATA, corpus_path=CORPUS)[0]
    with pytest.raises(FrozenInstanceError):
        passage.text = "changed"
    with pytest.raises(FrozenInstanceError):
        passage.source.url = "https://example.org/changed"


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("id", "", "id"),
        ("id", "no spaces please", "unique passage ID"),
        ("title", "", "title"),
        ("title", "English only", "Georgian"),
        ("topic", "unknown", "topic"),
        ("source_id", "MISSING", "unknown source"),
        ("text", "შეცვლილი ტექსტი.", "text differs"),
        ("text", " ", "text"),
        ("context", "Shortened context", "preserve the corpus context"),
        ("corpus_sentence_ids", [], "nonempty list"),
        ("corpus_sentence_ids", ["MISSING"], "unknown corpus sentence"),
        ("corpus_sentence_ids", ["I01", "I01"], "duplicate values"),
        ("corpus_sentence_ids", "I01", "nonempty list"),
        ("source_locations", ["Unknown location"], "locations differ"),
        ("source_locations", [], "nonempty list"),
    ],
)
def test_invalid_or_stale_passages_fail_with_a_field_path(
    book, corpus, field, value, message
):
    book["passages"][0][field] = value
    with pytest.raises(PassageError, match=message) as error:
        validate_passages(book, corpus)
    assert "$.passages[0]" in str(error.value)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("id", "not a source id", "source ID"),
        ("kind", "blog", "source kind"),
        ("title", "", "title"),
        ("publisher", None, "publisher"),
        ("url", "http://example.org", "HTTPS"),
        ("url", "https://", "HTTPS"),
        ("url", "https://example.org/with spaces", "HTTPS"),
        ("url", "https://[broken", "malformed source URL"),
        ("url", "https://example.org:bad", "malformed source URL"),
        ("url", "https://example.org/different", "metadata differs"),
        ("collected_on", "2026-13-40", "YYYY-MM-DD"),
        ("collected_on", "20261224", "YYYY-MM-DD"),
        ("collected_on", "2026-12-25", "metadata differs"),
        ("license", [], "license"),
        ("license", "Invented license", "metadata differs"),
    ],
)
def test_invalid_source_metadata_is_rejected(book, corpus, field, value, message):
    book["sources"][0][field] = value
    with pytest.raises(PassageError, match=message):
        validate_passages(book, corpus)


def test_source_and_passage_ids_cannot_be_duplicated(book, corpus):
    duplicate_source = deepcopy(book)
    duplicate_source["sources"].append(deepcopy(book["sources"][0]))
    with pytest.raises(PassageError, match="unique source ID"):
        validate_passages(duplicate_source, corpus)
    book["passages"][1]["id"] = book["passages"][0]["id"]
    with pytest.raises(PassageError, match="unique passage ID"):
        validate_passages(book, corpus)


def test_same_evidence_cannot_be_duplicated_under_a_different_passage_id(book, corpus):
    duplicate = deepcopy(book["passages"][0])
    duplicate["id"] = "P999"
    book["passages"].append(duplicate)
    with pytest.raises(PassageError, match="duplicate passage text"):
        validate_passages(book, corpus)


def test_reordered_sentences_and_mixed_sources_are_not_silently_accepted(book, corpus):
    reordered = deepcopy(book)
    reordered["passages"][0]["corpus_sentence_ids"].reverse()
    reordered["passages"][0]["source_locations"].reverse()
    with pytest.raises(PassageError, match="text differs"):
        validate_passages(reordered, corpus)
    book["passages"][0]["corpus_sentence_ids"] = ["I01", "L06"]
    with pytest.raises(PassageError, match="metadata differs"):
        validate_passages(book, corpus)


def test_authored_dialogues_are_not_used_as_quoted_legal_evidence(book, corpus):
    book["passages"][0]["corpus_sentence_ids"] = ["C01"]
    with pytest.raises(
        PassageError, match="quoted legal, informative or scientific evidence"
    ):
        validate_passages(book, corpus)


def test_changed_corpus_quotes_invalidate_passages(book, corpus):
    changed = deepcopy(corpus)
    next(s for s in changed["sentences"] if s["id"] == "I01")["text"] += " დამატება."
    with pytest.raises(PassageError, match="text differs"):
        validate_passages(book, changed)


@pytest.mark.parametrize(
    "field,value",
    [("schema_version", "2.0"), ("sources", []), ("passages", []), ("description", "")],
)
def test_root_fields_are_validated(book, corpus, field, value):
    book[field] = value
    with pytest.raises(PassageError):
        validate_passages(book, corpus)


def test_unknown_fields_and_unused_sources_are_rejected(book, corpus):
    extra = deepcopy(book)
    extra["passages"][0]["unexpected"] = "value"
    with pytest.raises(PassageError, match="expected fields"):
        validate_passages(extra, corpus)
    unused = deepcopy(book["sources"][0])
    unused["id"] = "UNUSED"
    book["sources"].append(unused)
    with pytest.raises(PassageError, match="unused source"):
        validate_passages(book, corpus)


@pytest.mark.parametrize(
    "raw,message",
    [
        (b"not json", "Expecting value"),
        (b'{"schema_version":"1.0","schema_version":"2.0"}', "Duplicate JSON key"),
        (b"\xff", "codec"),
    ],
)
def test_bad_files_produce_an_actionable_passage_error(tmp_path, raw, message):
    path = tmp_path / "passages.json"
    path.write_bytes(raw)
    with pytest.raises(PassageError, match=message) as error:
        load_passages(path, corpus_path=CORPUS)
    assert str(path) in str(error.value)


def test_missing_passage_or_corpus_files_are_wrapped(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(PassageError, match=r"missing\.json"):
        load_passages(missing, corpus_path=CORPUS)
    with pytest.raises(PassageError, match=r"missing\.json"):
        load_passages(DATA, corpus_path=missing)


def test_cli_reports_collection_statistics(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["passages", str(PROJECT_ROOT)])
    main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["passages"] == 42
    assert summary["sources"] == 17
    assert summary["corpus_sentences"] == 52
    assert sum(summary["topics"].values()) == 42
