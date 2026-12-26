"""Combine Kaikki and KATAG into a source-aware lexical candidate index.

Usage: python -m ufleba_lens.lexicon.build KAIKKI_DIR KATAG_DIR OUTPUT_DIR

forms.jsonl.gz groups written forms and retains alternative source analyses,
including raw tags and record references. lemmas.csv is a unique lemma/POS index
for browsing candidates, not proof that homonymous entries are one lexeme.
Source verb citation forms are never silently converted to masdars or equated
across conventions. Kaikki form-of/alternative-of links remain explicit; a word
labelled only as an inflection is not promoted to its own lemma. Compound KATAG
tags remain opaque source evidence; only their primary POS is mapped here.

This resource supplies lexical candidates, not stems, inflection classes, or an
FST. Licensing/provenance metadata propagates from each raw source. No Hunspell,
corpus gold labels, or model predictions participate in the build.
"""

import argparse
import csv
import gzip
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ufleba_lens.lexicon.importers import parse_tagging_line

_KAIKKI_POS = {
    "noun": ("noun",),
    "verb": ("verb",),
    "adj": ("adjective",),
    "adv": ("adverb",),
    "name": ("proper_noun",),
    "pron": ("pronoun",),
    "det": ("determiner",),
    "num": ("numeral",),
    "intj": ("interjection",),
    "particle": ("particle",),
    "postp": ("adposition",),
    "prep": ("adposition",),
    # Kaikki's generic conjunction label does not establish either subtype.
    "conj": ("coordinating_conjunction", "subordinating_conjunction"),
    "symbol": ("symbol",),
}


def _katag_pos(tag: str) -> str:
    primary = tag.split(":", 1)[0]
    if primary in {"CC", "CS", "II", "IJ", "UU", "AUX"}:
        return {
            "CC": "coordinating_conjunction",
            "CS": "subordinating_conjunction",
            "II": "adposition",
            "IJ": "interjection",
            "UU": "interjection",
            "AUX": "auxiliary_verb",
        }[primary]
    return {
        "N": "noun",
        "V": "verb",
        "J": "adjective",
        "R": "adverb",
        "P": "pronoun",
        "M": "numeral",
        "X": "particle",
        "Y": "punctuation",
    }.get(primary[:1], "other")


def _text(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip())


def _kaikki_lemmas(entry: dict):
    senses = entry.get("senses", [])
    if not senses:
        yield None, "unclassified", None
    for sense_number, sense in enumerate(senses, 1):
        linked = False
        for relation in ("form_of", "alt_of"):
            for link in sense.get(relation, []):
                lemma = link.get("word")
                if isinstance(lemma, str) and lemma.strip():
                    linked = True
                    yield _text(lemma), relation, sense_number
        if not linked:
            tags = sense.get("tags", [])
            if (
                any(tag in tags for tag in ("form-of", "alt-of"))
                or sense.get("form_of")
                or sense.get("alt_of")
            ):
                yield None, "unresolved_form_link", sense_number
            else:
                yield _text(entry["word"]), "headword", sense_number


def _kaikki_readings(paths, source_counts):
    """Yield source-linked headword/form-of candidates, without promoting inflections."""
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                entry = json.loads(line)
                source_counts["kaikki_records"] += 1
                for lemma, relation, sense_number in _kaikki_lemmas(entry):
                    for pos in _KAIKKI_POS.get(entry["pos"], ("other",)):
                        yield (
                            entry["word"],
                            lemma,
                            pos,
                            "wiktionary_headword",
                            {
                                "source": "kaikki",
                                "raw_file": path.name,
                                "line": line_number,
                                "sense": sense_number,
                                "label": entry["pos"],
                                "lemma_relation": relation,
                            },
                        )


def _katag_readings(path, source_counts, unmapped_tags):
    """Map primary POS while retaining every source tag and citation form."""
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            for form, tag, lemma in parse_tagging_line(line):
                source_counts["katag_readings"] += 1
                pos = _katag_pos(tag)
                if pos == "other" and not tag.startswith("F"):
                    unmapped_tags.add(tag)
                if lemma in {"?", "_", "<unknown>", "UNKNOWN"} and pos not in {
                    "punctuation",
                    "symbol",
                }:
                    lemma = None
                yield (
                    form,
                    lemma,
                    pos,
                    "katag_source_citation",
                    {
                        "source": "katag",
                        "raw_file": path.name,
                        "line": line_number,
                        "label": tag,
                        "lemma_relation": "source_lemma",
                    },
                )


def _write_indices(staging, forms, lemma_index):
    """Write a deterministic machine index and a readable lemma/POS view."""
    with (
        (staging / "forms.jsonl.gz").open("wb") as output,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=output, mtime=0, compresslevel=6
        ) as compressed,
    ):
        for form, readings in sorted(forms.items()):
            candidates = sorted(
                readings.values(),
                key=lambda r: (
                    r["part_of_speech"],
                    r["lemma"] or "",
                    r["lemma_convention"],
                ),
            )
            record = {"form": form, "readings": candidates}
            compressed.write(
                (
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
            )
    with (staging / "lemmas.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "lemma",
                "part_of_speech",
                "sources",
                "lemma_conventions",
                "surface_forms",
            ]
        )
        for (lemma, pos), item in sorted(lemma_index.items()):
            writer.writerow(
                [
                    lemma,
                    pos,
                    "|".join(sorted(item["sources"])),
                    "|".join(sorted(item["conventions"])),
                    len(item["forms"]),
                ]
            )


def build_lexicon(
    kaikki_directory: str | Path, katag_directory: str | Path, destination: str | Path
) -> dict:
    """Build deterministic candidate files atomically from the two raw snapshots."""
    kaikki, katag, destination = map(
        Path, (kaikki_directory, katag_directory, destination)
    )
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    source_metadata = {
        name: json.loads((directory / "source.json").read_text(encoding="utf-8"))
        for name, directory in (("kaikki", kaikki), ("katag", katag))
    }
    forms = defaultdict(dict)
    lemma_index = defaultdict(
        lambda: {"sources": set(), "conventions": set(), "forms": set()}
    )
    source_counts = Counter()
    unmapped_tags = set()

    def add(form, lemma, pos, convention, evidence):
        form = _text(form)
        lemma = _text(lemma) if lemma is not None else None
        key = (lemma, pos, convention)
        reading = forms[form].setdefault(
            key,
            {
                "lemma": lemma,
                "part_of_speech": pos,
                "lemma_convention": convention,
                "evidence": [],
            },
        )
        if evidence not in reading["evidence"]:
            reading["evidence"].append(evidence)
        if lemma is not None:
            item = lemma_index[(lemma, pos)]
            item["sources"].add(evidence["source"])
            item["conventions"].add(convention)
            item["forms"].add(form)

    raw_files = sorted(kaikki.glob("*.jsonl.gz"))
    if not raw_files:
        raise ValueError("Kaikki directory contains no raw POS files")
    raw_name = source_metadata["katag"]["raw_file"]
    if not isinstance(raw_name, str) or Path(raw_name).name != raw_name:
        raise ValueError(
            "KATAG raw_file must be a filename within its source directory"
        )
    path = katag / raw_name
    input_checksums = {
        f"kaikki/{item.name}": hashlib.sha256(item.read_bytes()).hexdigest()
        for item in raw_files
    }
    input_checksums[f"katag/{path.name}"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    for reading in _kaikki_readings(raw_files, source_counts):
        add(*reading)
    for reading in _katag_readings(path, source_counts, unmapped_tags):
        add(*reading)
    if not source_counts["kaikki_records"] or not source_counts["katag_readings"]:
        raise ValueError("Both sources must contain lexical records")
    if (
        source_counts["kaikki_records"] != source_metadata["kaikki"]["source_records"]
        or source_counts["katag_readings"]
        != source_metadata["katag"]["source_readings"]
    ):
        raise ValueError("Raw record counts do not match the source manifests")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lexicon-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        _write_indices(staging, forms, lemma_index)
        pos_counts = Counter(pos for lemma, pos in lemma_index)
        metadata = {
            "schema_version": "1.0",
            "built_at_utc": datetime.now(UTC).isoformat(),
            "sources": source_metadata,
            "raw_source_directories": {"kaikki": str(kaikki), "katag": str(katag)},
            "input_file_sha256": input_checksums,
            "source_counts": dict(source_counts),
            "written_forms": len(forms),
            "readings": sum(len(readings) for readings in forms.values()),
            "lemma_pos_pairs": len(lemma_index),
            "lemma_pos_pairs_by_pos": dict(sorted(pos_counts.items())),
            "unmapped_katag_tags": sorted(unmapped_tags),
            "notes": [
                "Candidate index, not a reviewed FST lexicon: stems and inflection classes remain to be assigned.",
                "NFC and field-edge whitespace normalization only; case and internal spaces are preserved.",
                "Source analyses, tags, lemma conventions, and record references stay separate. No automatic finite-verb-to-masdar conversion.",
                "Identical lemma/POS strings share a CSV row for browsing; this does not establish lexeme identity or remove homonyms.",
                "Kaikki generic conjunctions yield both coordinating and subordinating alternatives. Unsupported lexical categories remain other with their source labels.",
                "Source tags are mapped only to primary POS; compound tags are not decomposed or treated as a full morphological analysis.",
                "KATAG reuse licence is not declared upstream; local combination does not establish redistribution permission.",
                "Only Kaikki and KATAG are included. Corpus annotations are not used to fill gaps or evaluate themselves.",
            ],
        }
        (staging / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kaikki_directory", type=Path)
    parser.add_argument("katag_directory", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    metadata = build_lexicon(
        args.kaikki_directory, args.katag_directory, args.destination
    )
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "written_forms",
                    "readings",
                    "lemma_pos_pairs",
                    "lemma_pos_pairs_by_pos",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
