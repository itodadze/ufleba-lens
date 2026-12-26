"""Import downloaded Georgian lexical snapshots without changing raw records.

Usage: python -m ufleba_lens.lexicon.importers SOURCE.jsonl OUTPUT_DIRECTORY
For the tagging lexicon: add --format katag and supply its headerless TSV file.

Kaikki records are preserved byte-for-byte within gzip files grouped by source
POS. Its headwords.csv is a word/POS index, not a reviewed lemma list:
inflected, alternative, mixed, and unclassified entries remain distinguished.
Different POS readings and etymology records are never merged in the raw files.
No stems, inflection classes, or masdar lemmas are guessed. The importer is offline;
the source URL, checksum, attribution, and processing notes are recorded separately.
The KATAG import likewise preserves its TSV and records its pinned revision and
undeclared data licensing status.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

SOURCE_URL = (
    "https://kaikki.org/dictionary/Georgian/kaikki.org-dictionary-Georgian.jsonl"
)
SOURCE_PAGE = "https://kaikki.org/dictionary/Georgian/index.html"
KATAG_REVISION = "05c9846e4ea701f08f6215806aa4daadc69c8074"
KATAG_REPOSITORY = "https://github.com/SophikoComp/TreeTagger-for-Georgian"
KATAG_SOURCE_URL = (
    "https://raw.githubusercontent.com/SophikoComp/TreeTagger-for-Georgian/"
    f"{KATAG_REVISION}/fullform_lexicon.txt"
)


def _sense_kinds(entry: dict) -> set[str]:
    senses = entry.get("senses", [])
    if not isinstance(senses, list) or any(not isinstance(s, dict) for s in senses):
        raise TypeError("senses must be a list of objects")
    kinds = set()
    for sense in senses:
        tags = sense.get("tags", [])
        if not isinstance(tags, list):
            raise TypeError("sense tags must be a list")
        inflected = bool(sense.get("form_of")) or "form-of" in tags
        alternative = bool(sense.get("alt_of")) or "alt-of" in tags
        if inflected:
            kinds.add("inflected_form")
        if alternative:
            kinds.add("alternative_form")
        if not inflected and not alternative:
            kinds.add("headword_candidate")
    return kinds or {"unclassified"}


def import_kaikki(
    source: str | Path,
    destination: str | Path,
    *,
    source_url: str = SOURCE_URL,
    last_modified: str | None = None,
) -> dict:
    """Import one snapshot atomically; refuse to overwrite an existing directory.

    Malformed or non-Georgian records fail with a line number. Neither a partial
    import nor a vocabulary silently stripped of unsupported records is published.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    pairs = {}
    digest = hashlib.sha256()
    source_bytes = 0

    with TemporaryDirectory(prefix=".kaikki-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        writers = {}
        with source.open("rb") as stream, ExitStack() as stack:
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                source_bytes += len(line)
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    if not isinstance(entry, dict):
                        raise TypeError("entry must be an object")
                    if entry.get("lang_code") != "ka":
                        raise ValueError("expected Georgian lang_code=ka")
                    word, pos = entry.get("word"), entry.get("pos")
                    if not isinstance(word, str) or not word.strip():
                        raise ValueError("word must be a nonblank string")
                    if not isinstance(pos, str) or not re.fullmatch(
                        r"[a-z][a-z_]*", pos
                    ):
                        raise ValueError("POS must be a safe lowercase source label")
                    kinds = _sense_kinds(entry)
                except (TypeError, ValueError, UnicodeError) as exc:
                    raise ValueError(f"Line {line_number}: {exc}") from exc

                if pos not in writers:
                    output = stack.enter_context(
                        (staging / f"{pos}.jsonl.gz").open("wb")
                    )
                    writers[pos] = stack.enter_context(
                        gzip.GzipFile(
                            filename="",
                            mode="wb",
                            fileobj=output,
                            mtime=0,
                            compresslevel=6,
                        )
                    )
                writers[pos].write(line)
                counts[pos] += 1
                pair = pairs.setdefault((word, pos), {"records": 0, "kinds": set()})
                pair["records"] += 1
                pair["kinds"].update(kinds)

        if not counts:
            raise ValueError("Source contains no Georgian dictionary entries")
        pair_counts, kind_counts = Counter(), Counter()
        with (staging / "headwords.csv").open(
            "w", encoding="utf-8", newline=""
        ) as output:
            writer = csv.writer(output)
            writer.writerow(
                ["word", "source_pos", "entry_kind", "records", "source_url"]
            )
            for (word, pos), pair in sorted(pairs.items()):
                kind = next(iter(pair["kinds"])) if len(pair["kinds"]) == 1 else "mixed"
                writer.writerow(
                    [
                        word,
                        pos,
                        kind,
                        pair["records"],
                        f"https://en.wiktionary.org/wiki/{quote(word, safe='')}#Georgian",
                    ]
                )
                pair_counts[pos] += 1
                kind_counts[kind] += 1

        metadata = {
            "source": "Kaikki / English Wiktionary: Georgian",
            "source_url": source_url,
            "source_page": SOURCE_PAGE,
            "imported_at_utc": datetime.now(UTC).isoformat(),
            "http_last_modified": last_modified,
            "source_sha256": digest.hexdigest(),
            "source_bytes": source_bytes,
            "source_encoding": "UTF-8 JSONL; checksum and byte count refer to uncompressed input, not gzip transport.",
            "source_records": sum(counts.values()),
            "distinct_words": len({word for word, pos in pairs}),
            "word_pos_pairs": len(pairs),
            "records_by_source_pos": dict(sorted(counts.items())),
            "word_pos_pairs_by_source_pos": dict(sorted(pair_counts.items())),
            "index_entry_kinds": dict(sorted(kind_counts.items())),
            "processing": [
                "Original JSONL records preserved within POS partitions; compression only.",
                "CSV groups identical word/POS pairs; raw homonym/etymology records remain separate.",
                "Headword candidates are source dictionary entries, not verified FST lemmas.",
                "Inflected/alternative senses are identified from form_of/alt_of relations and tags; mixed pairs remain marked mixed.",
                "Source POS labels are retained (e.g. adj=adjective, adv=adverb, name=proper name).",
                "The upstream postprocessed export was marked deprecated; this is a pinned snapshot.",
            ],
            "attribution": "Wiktionary contributors; extraction and postprocessing by Kaikki/Wiktextract (Tatu Ylonen and contributors).",
            "licensing": {
                "wiktionary_text": "CC-BY-SA-4.0 (also available under GFDL); other source material retains its original terms.",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "source_terms": "https://en.wiktionary.org/wiki/Wiktionary:Copyrights",
                "note": "External dictionary data is not covered by the repository's software license. Entry URLs in headwords.csv link to attribution/history.",
            },
        }
        (staging / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return metadata


def parse_tagging_line(line: str) -> tuple[tuple[str, str, str], ...]:
    """Read a headerless TSV form followed by tag/lemma pairs; blank pairs are padding.

    Return all analyses. Stripping field-edge whitespace does not convert source
    lemmas or split bound components encoded inside a compound tag.
    """
    if not line.strip():
        return ()
    cells = line.rstrip("\r\n").split("\t")
    if len(cells) < 3 or len(cells) % 2 != 1:
        raise ValueError("expected a form followed by tab-separated tag/lemma pairs")
    form = cells[0].strip()
    if not form:
        raise ValueError("form must be nonblank")
    pairs = []
    for tag, lemma in zip(cells[1::2], cells[2::2], strict=True):
        tag, lemma = tag.strip(), lemma.strip()
        if not tag and not lemma:
            continue
        if not tag or not lemma:
            raise ValueError("each analysis needs both a tag and a source lemma")
        pairs.append((form, tag, lemma))
    if not pairs:
        raise ValueError("each nonblank line needs at least one analysis")
    return tuple(pairs)


def import_katag(
    source: str | Path,
    destination: str | Path,
    *,
    source_url: str = KATAG_SOURCE_URL,
    revision: str = KATAG_REVISION,
) -> dict:
    """Save a validated, byte-preserving local research copy of the tagging lexicon.

    The upstream repository does not declare a data reuse licence at the pinned
    revision. Record that explicitly; no redistribution permission is inferred.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    source_bytes = source_lines = readings = 0
    with TemporaryDirectory(prefix=".katag-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        with (
            source.open("rb") as stream,
            (staging / "fullform_lexicon.tsv.gz").open("wb") as output,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=output, mtime=0, compresslevel=6
            ) as compressed,
        ):
            for line_number, line in enumerate(stream, 1):
                try:
                    pairs = parse_tagging_line(line.decode("utf-8-sig"))
                except (ValueError, UnicodeError) as exc:
                    raise ValueError(f"Line {line_number}: {exc}") from exc
                digest.update(line)
                source_bytes += len(line)
                source_lines += bool(pairs)
                readings += len(pairs)
                compressed.write(line)
        if not readings:
            raise ValueError("Source contains no tagging analyses")
        metadata = {
            "source": "Sophiko Daraselia / KATAG Georgian tagging lexicon",
            "source_url": source_url,
            "repository": KATAG_REPOSITORY,
            "revision": revision,
            "raw_file": "fullform_lexicon.tsv.gz",
            "source_sha256": digest.hexdigest(),
            "source_bytes": source_bytes,
            "source_lines": source_lines,
            "source_readings": readings,
            "imported_at_utc": datetime.now(UTC).isoformat(),
            "licence_status": "not_declared",
            "licence_note": "Local research copy; data reuse/redistribution terms remain to be clarified. Public availability is not treated as a licence.",
            "attribution": "Sophiko Daraselia: Issues in Training the TreeTagger for Georgian; Computational Analysis of Morphosyntactic Categories in Georgian.",
            "processing": "Source TSV bytes preserved; gzip compression only. Source verb citation forms are not converted to masdars.",
        }
        (staging / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--format", choices=("kaikki", "katag"), default="kaikki")
    parser.add_argument("--source-url")
    parser.add_argument("--last-modified")
    parser.add_argument("--revision", default=KATAG_REVISION)
    args = parser.parse_args()
    if args.format == "katag":
        metadata = import_katag(
            args.source,
            args.destination,
            source_url=args.source_url or KATAG_SOURCE_URL,
            revision=args.revision,
        )
        summary = {
            key: metadata[key]
            for key in ("source_lines", "source_readings", "licence_status")
        }
    else:
        metadata = import_kaikki(
            args.source,
            args.destination,
            source_url=args.source_url or SOURCE_URL,
            last_modified=args.last_modified,
        )
        summary = {
            "source_records": metadata["source_records"],
            "word_pos_pairs": metadata["word_pos_pairs"],
            "records_by_source_pos": metadata["records_by_source_pos"],
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
