"""Build a source-aware verb lexicon, citation mappings and reusable FST rules.

Usage: python -m ufleba_lens.morphology.verbs.lexicon RAW_DIR REVIEW_DIR OUTPUT_DIR

Kaikki conjugation blocks are kept separate: a present-tense entry may contain
several preverb paradigms. Noun-from-verb links supply masdars, not subject tags.
KATAG tags follow Daraselia (2019), Appendix I; unspecified object agreement is
not filled in. Unmapped finite citations remain usable with source_citation as
their lemma convention. Automatic imports never read corpus annotation files.
Manual domain reviews were informed by the development corpus; its coverage
report is therefore not held-out accuracy.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ufleba_lens.lexicon.importers import parse_tagging_line
from ufleba_lens.morphology.verbs.fst import (
    VerbAnalysis,
    VerbFeatures,
    VerbForm,
    VerbRule,
    fit_rules,
)
from ufleba_lens.morphology.verbs.mappings import MasdarMapper
from ufleba_lens.morphology.verbs.patterns import VerbPatternModel

_WORD = re.compile(r"[ა-ჰ]+\Z")
_TAG = re.compile(r"V:([123])([SP])(?:([123])([SP]))?:([PIBFCDAERGS])\Z")
KATAG_SCREEVES = dict(
    zip(
        "PIBFCDAERGS",
        (
            "present",
            "imperfect",
            "present_subjunctive",
            "future",
            "conditional",
            "future_subjunctive",
            "aorist",
            "optative",
            "first_perfect",
            "pluperfect",
            "perfect_subjunctive",
        ),
        strict=False,
    )
)
_PERSON = {"first-person": 1, "second-person": 2, "third-person": 3}


def katag_features(tag: str) -> VerbFeatures | None:
    match = _TAG.fullmatch(tag)
    if not match:
        return None
    person, number, op, on, screeve = match.groups()
    return VerbFeatures(
        KATAG_SCREEVES[screeve],
        int(person),
        "singular" if number == "S" else "plural",
        int(op) if op else None,
        "singular" if on == "S" else "plural" if on else None,
        "object" if op else "unspecified",
    )


def kaikki_features(tags: list[str]) -> VerbFeatures | None:
    tags = set(tags)
    people, numbers = (
        tags.intersection(_PERSON),
        tags.intersection({"singular", "plural"}),
    )
    if (
        len(people) != 1
        or len(numbers) != 1
        or tags & {"participle", "noun-from-verb", "negative"}
    ):
        return None
    if "pluperfect" in tags:
        screeve = "pluperfect"
    elif "perfect" in tags:
        screeve = "perfect_subjunctive" if "subjunctive" in tags else "first_perfect"
    elif "optative" in tags or {"aorist", "subjunctive"} <= tags:
        screeve = "optative"
    elif "conditional" in tags:
        screeve = "conditional"
    elif "future" in tags:
        screeve = "future_subjunctive" if "subjunctive" in tags else "future"
    elif "imperfect" in tags:
        screeve = "imperfect"
    elif "present" in tags:
        screeve = "present_subjunctive" if "subjunctive" in tags else "present"
    elif "aorist" in tags:
        screeve = "aorist"
    elif "imperative" in tags:
        screeve = "unspecified"
    else:
        return None
    return VerbFeatures(
        screeve,
        _PERSON[next(iter(people))],
        next(iter(numbers)),
        mood="imperative" if "imperative" in tags else None,
        inverted=True if "inversion" in tags else None,
    )


def _word(value: str) -> str | None:
    if not isinstance(value, str):
        return None
    value = unicodedata.normalize("NFC", value.strip())
    return value if _WORD.fullmatch(value) else None


def _blocks(entry: dict):
    """Keep each inflection template's verbal nouns and finite forms together."""
    block = []
    for index, item in enumerate(entry.get("forms", []), 1):
        if "inflection-template" in item.get("tags", []):
            if block:
                yield block
            block = []
        elif "table-tags" not in item.get("tags", []):
            block.append((index, item))
    if block:
        yield block


def collect_verbs(raw_directory: str | Path, review_directory: str | Path):
    raw, reviews = Path(raw_directory), Path(review_directory)
    mapping = defaultdict(set)
    mapping_refs = defaultdict(list)
    preferred = {}
    noun_inventory = set()
    raw_forms = []
    counts = Counter()
    unknown_tags = Counter()

    def link(citation, lemma, reference):
        citation, lemma = _word(citation), _word(lemma)
        if citation and lemma:
            mapping[citation].add(lemma)
            mapping_refs[citation].append(reference)

    with gzip.open(raw / "kaikki/noun.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            entry = json.loads(line)
            if _word(entry.get("word")) and any(
                "noun-from-verb" in s.get("tags", [])
                or (not s.get("form_of") and not s.get("alt_of"))
                for s in entry.get("senses", [])
            ):
                noun_inventory.add(entry["word"])
            for sense_number, sense in enumerate(entry.get("senses", []), 1):
                if "noun-from-verb" in sense.get("tags", []):
                    for target in sense.get("form_of", []):
                        link(
                            target.get("word"),
                            entry["word"],
                            {
                                "source": "kaikki",
                                "raw_file": "noun.jsonl.gz",
                                "line": line_number,
                                "sense": sense_number,
                            },
                        )
    with (reviews / "mappings.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                not _word(row["source_citation"])
                or not _word(row["lemma"])
                or not row.get("reference")
            ):
                raise ValueError("Invalid reviewed verb mapping")
            preferred[row["source_citation"]] = row["lemma"]
            link(
                row["source_citation"],
                row["lemma"],
                {"source": "review", "reference": row["reference"]},
            )
    with gzip.open(raw / "kaikki/verb.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            entry = json.loads(line)
            counts["kaikki_records"] += 1
            if not _word(entry.get("word")):
                continue
            had_block = False
            for block_number, block in enumerate(_blocks(entry), 1):
                finite = [
                    (index, item, kaikki_features(item.get("tags", [])))
                    for index, item in block
                    if _word(item.get("form"))
                ]
                finite = [item for item in finite if item[2] is not None]
                if not finite:
                    continue
                had_block = True
                future = {
                    item["form"]
                    for _, item, f in finite
                    if (f.screeve, f.person, f.number) == ("future", 3, "singular")
                }
                citation = next(iter(future)) if len(future) == 1 else entry["word"]
                masdars = {
                    _word(item.get("form"))
                    for _, item in block
                    if "noun-from-verb" in item.get("tags", [])
                    and "perfective" in item.get("tags", [])
                }
                masdars.discard(None)
                if not masdars:
                    masdars = {
                        _word(item.get("form"))
                        for _, item in block
                        if "noun-from-verb" in item.get("tags", [])
                    }
                    masdars.discard(None)
                for lemma in masdars:
                    reference = {
                        "source": "kaikki",
                        "raw_file": "verb.jsonl.gz",
                        "line": line_number,
                        "block": block_number,
                    }
                    link(citation, lemma, reference)
                    # Present citations can genuinely map to multiple preverb lexemes.
                    link(entry["word"], lemma, reference)
                reviewed = preferred.get(citation) or (
                    preferred.get(entry["word"])
                    if not masdars or masdars == {entry["word"]}
                    else None
                )
                if reviewed:
                    preferred[citation] = reviewed
                for index, item, features in finite:
                    warning = any(
                        tag.startswith("error-") for tag in item.get("tags", [])
                    )
                    raw_forms.append(
                        (
                            citation,
                            item["form"],
                            features,
                            "source_warning" if warning else "source_supported",
                            {
                                "source": "kaikki",
                                "raw_file": "verb.jsonl.gz",
                                "line": line_number,
                                "item": index,
                                "block": block_number,
                                "tags": item.get("tags", []),
                            },
                        )
                    )
            for sense_number, sense in enumerate(entry.get("senses", []), 1):
                features = kaikki_features(sense.get("tags", []))
                if not features:
                    continue
                for target in sense.get("form_of", []):
                    citation = _word(target.get("word"))
                    if citation:
                        raw_forms.append(
                            (
                                citation,
                                entry["word"],
                                features,
                                "source_form_of",
                                {
                                    "source": "kaikki",
                                    "raw_file": "verb.jsonl.gz",
                                    "line": line_number,
                                    "sense": sense_number,
                                },
                            )
                        )
            counts["kaikki_conjugation_records"] += had_block
    manifest = json.loads((raw / "katag/source.json").read_text(encoding="utf-8"))
    filename = manifest["raw_file"]
    if Path(filename).name != filename:
        raise ValueError("Unsafe KATAG filename")
    with gzip.open(raw / "katag" / filename, "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            for item_number, (word, tag, citation) in enumerate(
                parse_tagging_line(line), 1
            ):
                if tag.startswith("N") and _word(citation):
                    noun_inventory.add(citation)
                if not tag.startswith("V:"):
                    continue
                counts["katag_verb_readings"] += 1
                features = katag_features(tag)
                if features and _word(word) and _word(citation):
                    raw_forms.append(
                        (
                            citation,
                            word,
                            features,
                            "source_supported",
                            {
                                "source": "katag",
                                "raw_file": filename,
                                "line": line_number,
                                "item": item_number,
                                "tag": tag,
                            },
                        )
                    )
                else:
                    unknown_tags[tag] += 1
    known_pairs = []
    for citation in mapping.keys() | preferred.keys():
        targets = {preferred[citation]} if citation in preferred else mapping[citation]
        if len(targets) == 1:
            known_pairs.append((citation, next(iter(targets))))
    mapper = MasdarMapper(known_pairs, noun_inventory)
    inferred = set()
    for citation in sorted({item[0] for item in raw_forms}):
        if citation in preferred or mapping.get(citation):
            continue
        target, support = mapper.predict(citation)
        if target:
            mapping[citation].add(target)
            inferred.add(citation)
            mapping_refs[citation].append(
                {
                    "source": "mapping_rule",
                    "support": support,
                    "noun_inventory_attested": True,
                }
            )
    counts["inferred_masdar_mappings"] = len(inferred)
    forms = {}
    evidence = defaultdict(list)
    for citation, word, features, origin, reference in raw_forms:
        lemmas = (
            {preferred[citation]}
            if citation in preferred
            else mapping.get(citation) or {citation}
        )
        convention = (
            "verbal_noun"
            if citation in preferred or mapping.get(citation)
            else "source_citation"
        )
        for lemma in sorted(lemmas):
            lemma_origin = (
                "reviewed"
                if citation in preferred
                else "rule_inferred"
                if citation in inferred
                else "source_supported"
                if mapping.get(citation)
                else "unmapped"
            )
            analysis = VerbAnalysis(
                lemma, convention, citation, features, origin, lemma_origin
            )
            key = (word, analysis)
            previous = forms.get(key)
            if previous is None or origin == "source_supported":
                forms[key] = VerbForm(word, analysis)
            evidence[key].append(reference)
    reviewed_forms = reviews / "forms.json"
    if reviewed_forms.exists():
        for row in json.loads(reviewed_forms.read_text(encoding="utf-8")):
            if not row.get("reference"):
                raise ValueError("Reviewed forms require references")
            analysis = VerbAnalysis(
                row["lemma"],
                "verbal_noun",
                row["source_citation"],
                VerbFeatures(**row["features"]),
                "reviewed",
                "reviewed",
            )
            item = VerbForm(row["form"], analysis)
            forms[(item.form, analysis)] = item
            evidence[(item.form, analysis)].append(
                {
                    "source": "review",
                    "reference": row["reference"],
                    "note": row.get("note", ""),
                }
            )
    return (
        tuple(forms.values()),
        evidence,
        mapping,
        preferred,
        mapping_refs,
        counts,
        unknown_tags,
    )


def _read_rules(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        result = []
        for row in csv.DictReader(stream):
            row.pop("reference", None)
            for name in ("object_person",):
                row[name] = int(row[name]) if row[name] else None
            row["object_number"] = row["object_number"] or None
            result.append(VerbRule(**row))
        return result


def build_verbs(
    raw_directory: str | Path, review_directory: str | Path, destination: str | Path
) -> dict:
    raw, reviews, destination = map(
        Path, (raw_directory, review_directory, destination)
    )
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    forms, evidence, mappings, preferred, refs, counts, unknown = collect_verbs(
        raw, reviews
    )
    pattern_model = VerbPatternModel.from_forms(forms)
    rules = list(pattern_model.select(fit_rules(forms))) + _read_rules(
        reviews / "rules.csv"
    )
    # Reviewed rules replace identical inferred structures, not other readings.
    unique = {}
    for rule in rules:
        key = tuple((k, v) for k, v in asdict(rule).items() if k != "evidence")
        if key not in unique or rule.evidence == "reviewed":
            unique[key] = rule
    rules = tuple(unique.values())
    citations = {item.analysis.source_citation for item in forms}
    mapped = {c for c in citations if c in preferred or mappings.get(c)}
    metadata = {
        "schema_version": "1.0",
        **counts,
        "finite_forms": len(forms),
        "written_forms": len({f.form for f in forms}),
        "source_citations": len(citations),
        "citations_with_masdar_mapping": len(mapped),
        "unmapped_citations": len(citations - mapped),
        "rules": len(rules),
        "rules_by_pattern": dict(Counter(rule.pattern for rule in rules)),
        "forms_by_screeve": dict(
            Counter(item.analysis.features.screeve for item in forms)
        ),
        "unparsed_tags": dict(unknown),
        "source_metadata": {
            name: json.loads((raw / name / "source.json").read_text(encoding="utf-8"))
            for name in ("kaikki", "katag")
        },
        "tagset_reference": "https://etheses.whiterose.ac.uk/id/eprint/25313/1/Sophiko_thesis_2019.pdf#page=227",
        "notes": [
            "Rules are fitted only to >=3 compatible subject cells including 1SG/2SG. Unseen generated cells are marked rule_inferred.",
            "Incomplete paradigms prefer a compatible screeve/stem-tail pattern only with >=8 source paradigms and 95% agreement; otherwise alternatives remain.",
            "Unknown object agreement stays unspecified; KATAG's O-slot is not automatically called an indirect object.",
            "Conjugation blocks retain their own preverb masdar. Unmapped citations explicitly use source_citation convention.",
            "Source extraction-warning tags remain in evidence; no source word is fetched at runtime. Corpus annotations are not build inputs.",
            "External data retains its original licensing; KATAG redistribution terms remain undeclared.",
        ],
        "inputs": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                raw / "kaikki/noun.jsonl.gz",
                raw / "kaikki/verb.jsonl.gz",
                raw
                / "katag"
                / json.loads((raw / "katag/source.json").read_text())["raw_file"],
                reviews / "mappings.csv",
                reviews / "rules.csv",
            )
        },
    }
    if (reviews / "forms.json").exists():
        metadata["inputs"][str(reviews / "forms.json")] = hashlib.sha256(
            (reviews / "forms.json").read_bytes()
        ).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".verbs-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        with (
            (staging / "forms.jsonl.gz").open("wb") as output,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=output, mtime=0
            ) as compressed,
        ):
            for item in sorted(
                forms,
                key=lambda x: (
                    x.analysis.lemma,
                    x.form,
                    str(asdict(x.analysis.features)),
                    x.analysis.source_citation,
                ),
            ):
                row = {
                    "form": item.form,
                    **asdict(item.analysis),
                    "sources": evidence[(item.form, item.analysis)],
                }
                compressed.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
        with (staging / "rules.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output, fieldnames=list(VerbRule.__dataclass_fields__)
            )
            writer.writeheader()
            writer.writerows(
                asdict(rule)
                for rule in sorted(
                    rules,
                    key=lambda x: (
                        x.lemma,
                        x.screeve,
                        x.source_citation,
                        x.pattern,
                        x.preverb,
                        x.stem,
                    ),
                )
            )
        with (staging / "mappings.csv").open(
            "w", encoding="utf-8", newline=""
        ) as output:
            writer = csv.writer(output)
            writer.writerow(["source_citation", "masdars", "status", "reference_count"])
            for citation in sorted(citations):
                lemmas = (
                    {preferred[citation]}
                    if citation in preferred
                    else mappings.get(citation, set())
                )
                writer.writerow(
                    [
                        citation,
                        "|".join(sorted(lemmas)),
                        "reviewed"
                        if citation in preferred
                        else "rule_inferred"
                        if any(
                            r.get("source") == "mapping_rule"
                            for r in refs.get(citation, [])
                        )
                        else "source_supported"
                        if len(lemmas) == 1
                        else "ambiguous"
                        if lemmas
                        else "unmapped",
                        len(refs.get(citation, ())),
                    ]
                )
        (staging / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw_directory", "review_directory", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    metadata = build_verbs(args.raw_directory, args.review_directory, args.destination)
    print(
        json.dumps(
            {
                k: metadata[k]
                for k in (
                    "finite_forms",
                    "written_forms",
                    "source_citations",
                    "citations_with_masdar_mapping",
                    "rules",
                    "rules_by_pattern",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
