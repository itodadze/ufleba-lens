"""Propose noun classes from Kaikki/KATAG evidence and publish accepted entries.

Usage: python -m ufleba_lens.morphology.nouns.lexicon RAW_DIR SEED_CSV REVIEWS_CSV OUTPUT_DIR

Source-supported acceptance requires an informative form and a unique compatible
pattern. Productive defaults and suffix backoff expand sparse entries separately
as rule-inferred. Contradictory observations block automatic promotion. Source
labels are evidence, not guaranteed truth; inference is not called attestation.
Explicit review decisions and the original curated seed take precedence and keep
their provenance. Corpus annotations are never read by this pipeline.

The common-noun patterns include stable vowel loans, stem alternations, plural-only
nouns and ASCII abbreviations. Composite KATAG tags, bound postpositions and
romanizations are excluded. Verbal nouns keep their own citation form rather than
their linked finite verb. Proper names and multiword headwords are separate scope.
Sparse evidence, homonyms, source spelling variants and conflicts remain visible.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ufleba_lens.lexicon.importers import parse_tagging_line
from ufleba_lens.morphology.nouns.fst import CASES, NUMBERS, NounEntry, realizations
from ufleba_lens.morphology.nouns.suffixes import SuffixModel

_LETTERS = re.compile(r"[ა-ჰ]+\Z")
_KATAG_CASES = dict(
    zip(
        "NEDGIAV",
        (
            "nominative",
            "ergative",
            "dative",
            "genitive",
            "instrumental",
            "adverbial",
            "vocative",
        ),
        strict=False,
    )
)
_FIELDS = ("lemma", "stem", "alternate_stem", "inflection_class")
_DIAGNOSTICS = (("genitive", "singular"), ("nominative", "plural"))


@dataclass
class Evidence:
    lemma: str
    sources: set[str] = field(default_factory=set)
    references: list[dict] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)

    def cells(self) -> dict[tuple[str, str], set[str]]:
        result = defaultdict(set)
        for item in self.observations:
            result[(item["case"], item["number"])].add(item["form"])
        return dict(result)


def _text(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip())


def _features(tags: list[str]) -> tuple[str, str] | None:
    tags = set(tags)
    cases, numbers = tags.intersection(CASES), tags.intersection(NUMBERS)
    # Strictly exclude bound postpositions and all additional feature qualifiers.
    if len(cases) == len(numbers) == 1 and tags == cases | numbers:
        return next(iter(cases)), next(iter(numbers))
    return None


def collect_evidence(raw_directory: str | Path) -> dict[str, Evidence]:
    """Read noun headwords and tagged forms, retaining raw record references."""
    raw = Path(raw_directory)
    evidence = {}

    def add(lemma, source, reference, observations):
        lemma = _text(lemma)
        if not lemma or lemma in {"?", "_", "<unknown>", "UNKNOWN"}:
            return
        item = evidence.setdefault(lemma, Evidence(lemma))
        item.sources.add(source)
        item.references.append(reference)
        item.observations.extend(observations)

    with gzip.open(raw / "kaikki/noun.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            entry = json.loads(line)
            if entry.get("lang_code") != "ka" or entry.get("pos") != "noun":
                raise ValueError(f"Unexpected Kaikki noun record at line {line_number}")
            reference = {
                "source": "kaikki",
                "raw_file": "noun.jsonl.gz",
                "line": line_number,
            }
            headword = any(
                "noun-from-verb" in sense.get("tags", [])
                or not (
                    sense.get("form_of")
                    or sense.get("alt_of")
                    or set(sense.get("tags", [])) & {"form-of", "alt-of"}
                )
                for sense in entry.get("senses", [])
            )
            if headword:
                reference["noun_headword"] = True
                plural_only = bool(entry.get("senses")) and all(
                    "plural-only" in s.get("tags", []) for s in entry["senses"]
                )
                observations = [
                    {
                        "form": entry["word"],
                        "case": "nominative",
                        "number": "plural" if plural_only else "singular",
                        **reference,
                        "headword": True,
                    }
                ]
                for item_number, item in enumerate(entry.get("forms", []), 1):
                    features = _features(item.get("tags", []))
                    if item.get("tags") == ["plural"]:
                        features = ("nominative", "plural")
                    if features and _LETTERS.fullmatch(item.get("form", "")):
                        case, number = features
                        observations.append(
                            {
                                "form": _text(item["form"]),
                                "case": case,
                                "number": "plural" if plural_only else number,
                                "source_number": number,
                                **reference,
                                "item": item_number,
                            }
                        )
                add(entry["word"], "kaikki", reference, observations)
                if plural_only:
                    evidence[_text(entry["word"])].tags.add("plural_only")
            # An inflected dictionary entry contributes its linked lemma, never
            # a spurious base entry for its own written form.
            for sense_number, sense in enumerate(entry.get("senses", []), 1):
                features = _features(
                    [t for t in sense.get("tags", []) if t != "form-of"]
                )
                if not features:
                    continue
                for target in sense.get("form_of", []):
                    lemma = target.get("word")
                    if not isinstance(lemma, str):
                        continue
                    observations = []
                    if features and _LETTERS.fullmatch(entry["word"]):
                        case, number = features
                        observations = [
                            {
                                "form": _text(entry["word"]),
                                "case": case,
                                "number": number,
                                **reference,
                                "sense": sense_number,
                            }
                        ]
                    add(lemma, "kaikki", reference, observations)

    manifest = json.loads((raw / "katag/source.json").read_text(encoding="utf-8"))
    filename = manifest["raw_file"]
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError("KATAG raw_file must be a filename")
    with gzip.open(raw / "katag" / filename, "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            for item_number, (form, tag, lemma) in enumerate(
                parse_tagging_line(line), 1
            ):
                if not tag.startswith("N"):
                    continue
                reference = {
                    "source": "katag",
                    "raw_file": filename,
                    "line": line_number,
                    "item": item_number,
                    "tag": tag,
                }
                observations = []
                if re.fullmatch(r"N[SP][NEDGIAV]", tag) and _LETTERS.fullmatch(form):
                    observations = [
                        {
                            "form": _text(form),
                            "case": _KATAG_CASES[tag[2]],
                            "number": "singular" if tag[1] == "S" else "plural",
                            **reference,
                        }
                    ]
                add(lemma, "katag", reference, observations)
    names = raw / "kaikki/name.jsonl.gz"
    if names.exists():
        with gzip.open(names, "rt", encoding="utf-8") as stream:
            proper_names = {_text(json.loads(line)["word"]) for line in stream}
        for lemma, item in evidence.items():
            if lemma in proper_names and not any(
                r.get("noun_headword") for r in item.references
            ):
                item.tags.add("proper_name")
    return evidence


def propose_entries(
    lemma: str, *, cells: dict | None = None, plural_only: bool = False
) -> tuple[NounEntry, ...]:
    """Enumerate current-class hypotheses; spelling alone does not accept them."""
    if re.fullmatch(r"[A-Z][A-Z0-9]+", lemma):
        return (NounEntry(lemma, lemma, lemma, "foreign_abbreviation"),)
    if not _LETTERS.fullmatch(lemma) or len(lemma) < 2:
        return ()
    if plural_only and lemma.endswith("ები"):
        return (NounEntry(lemma, lemma[:-3], lemma[:-3], "plural_only"),)
    cells = cells or {}
    entries = []
    if lemma.endswith("ი") and lemma[-2] not in "აეიოუ":
        stem = lemma[:-1]
        entries.append(NounEntry(lemma, stem, stem, "consonant_stable"))
        for i in range(1, len(stem) - 1):
            if stem[i] in "აეო":
                alternate = stem[:i] + stem[i + 1 :]
                candidate = NounEntry(lemma, stem, alternate, "consonant_syncopating")
                if candidate not in entries:
                    entries.append(candidate)
        # An irregular allomorph must be attested, not guessed from a word ending.
        alternates = set()
        for (case, number), forms in cells.items():
            ending = {
                ("genitive", "singular"): "ის",
                ("instrumental", "singular"): "ით",
                ("adverbial", "singular"): "ად",
                ("nominative", "plural"): "ები",
            }.get((case, number))
            if ending:
                alternates.update(
                    form[: -len(ending)] for form in forms if form.endswith(ending)
                )
        for alternate in sorted(alternates):
            if (
                alternate
                and alternate[0] == stem[0]
                and alternate[-1] not in "აეიოუ"
                and all(e.alternate_stem != alternate for e in entries)
            ):
                entries.append(
                    NounEntry(lemma, stem, alternate, "consonant_alternating")
                )
        if cells.get(("dative", "singular"), set()) & {
            lemma + "ს",
            lemma + "სა",
        } or lemma + "მ" in cells.get(("ergative", "singular"), set()):
            entries.append(
                NounEntry(lemma, lemma, lemma[:-1], "vowel_i_truncating_plural")
            )
    elif lemma[-1] in "აეო":
        kind = {
            "ა": "vowel_a_truncating",
            "ე": "vowel_e_truncating",
            "ო": "vowel_o_stable",
        }[lemma[-1]]
        alternate = lemma if lemma.endswith("ო") else lemma[:-1]
        entries.append(NounEntry(lemma, lemma, alternate, kind))
        if lemma.endswith(("ა", "ე")):
            clipped = lemma[:-1]
            for i in range(1, len(clipped) - 1):
                if clipped[i] in "აეო":
                    candidate = NounEntry(
                        lemma,
                        lemma,
                        clipped[:i] + clipped[i + 1 :],
                        "vowel_a_syncopating_truncating"
                        if lemma.endswith("ა")
                        else "vowel_e_syncopating_truncating",
                    )
                    if candidate not in entries:
                        entries.append(candidate)
            kind = (
                "vowel_a_stable_singular" if lemma.endswith("ა") else "vowel_e_stable"
            )
            entries.append(NounEntry(lemma, lemma, lemma.removesuffix("ა"), kind))
        elif lemma.endswith("ო"):
            entries.append(NounEntry(lemma, lemma, lemma[:-1], "vowel_o_truncating"))
    elif lemma.endswith("უ"):
        entries.append(NounEntry(lemma, lemma, lemma, "vowel_u_stable"))
    elif lemma.endswith("ი"):
        entries.append(NounEntry(lemma, lemma, lemma[:-1], "vowel_i_truncating_plural"))
    return tuple(entries)


def _licensed_variants(entry: NounEntry, case: str, number: str) -> set[str]:
    return set(realizations(entry, case=case, number=number, include_extensions=True))


def _productive_default(lemma: str, compatible: list[NounEntry]) -> NounEntry | None:
    """Explicit default rules, labelled as inference rather than attestation."""
    desired = None
    if re.fullmatch(r"[A-Z][A-Z0-9]+", lemma):
        desired = "foreign_abbreviation"
    elif lemma.endswith("ა"):
        desired = "vowel_a_truncating"
    elif lemma.endswith("ე"):
        desired = "vowel_e_truncating"
    elif lemma.endswith("ო"):
        desired = "vowel_o_stable"
    elif lemma.endswith("უ"):
        desired = "vowel_u_stable"
    elif lemma.endswith("ი"):
        if len(lemma) > 1 and lemma[-2] in "აეიოუ":
            desired = "vowel_i_truncating_plural"
        elif not re.search(r"[აეო][ლრმნვ]ი$", lemma):
            desired = "consonant_stable"
        elif lemma.endswith("ებელი"):
            desired = "consonant_syncopating"
        elif lemma.endswith("ველი"):
            desired = "consonant_stable"
    choices = [e for e in compatible if e.inflection_class == desired]
    if len(choices) == 1:
        return choices[0]
    if desired == "consonant_syncopating":
        return next(
            (e for e in choices if e.alternate_stem == e.stem[:-2] + e.stem[-1]), None
        )
    return None


def assess(evidence: Evidence, *, _split: bool = True) -> dict:
    """Require diagnostic evidence and reject patterns contradicted by other cells."""
    cells = evidence.cells()
    candidates = propose_entries(
        evidence.lemma, cells=cells, plural_only="plural_only" in evidence.tags
    )
    compatible = [
        entry
        for entry in candidates
        if all(
            forms <= _licensed_variants(entry, case, number)
            for (case, number), forms in cells.items()
        )
    ]
    informative = any(key != ("nominative", "singular") for key in cells)
    inferred = _productive_default(evidence.lemma, compatible)
    if "proper_name" in evidence.tags:
        status, reason = "needs_review", "proper_name_outside_common_noun_scope"
        compatible = []
    elif not candidates:
        status, reason = "needs_review", "outside_supported_classes_or_spelling"
    elif (
        len(compatible) == 1
        and compatible[0].inflection_class == "consonant_alternating"
        and sum(key != ("nominative", "singular") for key in cells) < 2
    ):
        status, reason = "needs_review", "insufficient_irregular_stem_evidence"
        compatible = []
    elif len(compatible) == 1 and informative:
        status, reason = "source_supported", "unique_pattern_matches_observed_cells"
    elif inferred is not None:
        status, reason = (
            "rule_inferred",
            "productive_default_consistent_with_available_forms",
        )
        compatible = [inferred]
    elif compatible:
        status, reason = "needs_review", "multiple_supported_patterns"
    else:
        status, reason = "needs_review", "conflicting_or_unsupported_forms"
    # Distinct dictionary records can describe genuine homonyms. Preserve both
    # only when each has a supported paradigm and together they explain all data.
    if _split and not compatible and reason == "conflicting_or_unsupported_forms":
        groups = defaultdict(list)
        for observation in evidence.observations:
            if observation.get("source") == "kaikki":
                groups[observation["line"]].append(observation)
        separate = set()
        for observations in groups.values():
            subset = Evidence(
                evidence.lemma, observations=observations, tags=evidence.tags
            )
            if sum(key != ("nominative", "singular") for key in subset.cells()) < 2:
                continue
            result = assess(subset, _split=False)
            if result["status"] == "source_supported":
                separate.update(result["entries"])
        if len(separate) > 1 and all(
            forms
            <= set().union(
                *(_licensed_variants(entry, case, number) for entry in separate)
            )
            for (case, number), forms in cells.items()
        ):
            compatible = sorted(
                separate,
                key=lambda entry: (entry.inflection_class, entry.alternate_stem),
            )
            status, reason = "source_supported", "distinct_source_paradigms_preserved"
    return {
        "status": status,
        "reason": reason,
        "entries": compatible,
        "proposals": compatible or list(candidates),
    }


def _read_lexical_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError(f"Missing lexical columns in {path}")
        return list(reader)


def _entry(row: dict) -> NounEntry:
    return NounEntry.from_row(row)


def build_noun_lexicon(
    raw_directory: str | Path,
    seed_csv: str | Path,
    reviews_csv: str | Path,
    destination: str | Path,
) -> dict:
    """Build atomically; review data is explicit input and existing output is preserved."""
    raw, seed, reviews, destination = map(
        Path, (raw_directory, seed_csv, reviews_csv, destination)
    )
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    evidence = collect_evidence(raw)
    seed_entries = defaultdict(list)
    for row in _read_lexical_rows(seed):
        entry = _entry(row)
        seed_entries[entry.lemma].append(entry)
    decisions = defaultdict(list)
    for row in _read_lexical_rows(reviews):
        if (
            row.get("decision") not in {"accept", "accept_variant", "defer"}
            or not row.get("note")
            or not row.get("reference")
        ):
            raise ValueError(
                "Each review needs accept/accept_variant/defer, a note, and a reference"
            )
        lemma = (
            _entry(row).lemma
            if row["decision"] in {"accept", "accept_variant"}
            else _text(row["lemma"])
        )
        decisions[lemma].append(row)
    if set(seed_entries) & set(decisions):
        raise ValueError("Review entries must not override the curated seed")
    assessments = {lemma: assess(item) for lemma, item in evidence.items()}
    training = [
        entry
        for result in assessments.values()
        if result["status"] == "source_supported"
        for entry in result["entries"]
    ]
    training += [entry for entries in seed_entries.values() for entry in entries]
    training += [
        _entry(row)
        for rows in decisions.values()
        for row in rows
        if row["decision"] == "accept"
    ]
    suffix_model = SuffixModel(training)
    accepted, queue, records = [], [], []
    for lemma in sorted(evidence.keys() | seed_entries.keys() | decisions.keys()):
        item = evidence.get(lemma, Evidence(lemma))
        result = assessments.get(lemma) or assess(item)
        inference = {}
        if (
            result["status"] == "needs_review"
            and result["reason"] == "multiple_supported_patterns"
        ):
            prediction, inference = suffix_model.predict(lemma, result["entries"])
            if prediction is not None:
                result = {
                    **result,
                    "status": "rule_inferred",
                    "reason": "suffix_backoff_consistent_with_source_forms",
                    "entries": [prediction],
                }
        entries = (
            result["entries"]
            if result["status"] in {"source_supported", "rule_inferred"}
            else []
        )
        status, reason = result["status"], result["reason"]
        note = ""
        if lemma in seed_entries:
            entries, status, reason = (
                seed_entries[lemma],
                "seed_review",
                "original_curated_seed",
            )
        elif lemma in decisions:
            rows = decisions[lemma]
            if len({row["decision"] for row in rows}) != 1:
                raise ValueError(f"Conflicting review decisions for {lemma}")
            entries = (
                [_entry(row) for row in rows]
                if rows[0]["decision"] in {"accept", "accept_variant"}
                else []
            )
            status = (
                "source_spelling_variant"
                if rows[0]["decision"] == "accept_variant"
                else "manual_review"
                if entries
                else "needs_review"
            )
            reason = (
                "explicit_review_acceptance" if entries else "explicit_review_deferral"
            )
            note = " | ".join(row["note"] for row in rows)
        entries = [replace(entry, evidence=status) for entry in entries]
        for entry in entries:
            accepted.append(
                {
                    **entry.to_row(),
                    "decision": status,
                    "sources": "|".join(sorted(item.sources)),
                    "review_note": note,
                }
            )
        if not entries:
            cells = item.cells()
            queue.append(
                {
                    "lemma": lemma,
                    "reason": reason,
                    "sources": "|".join(sorted(item.sources)),
                    "proposed_classes": "|".join(
                        sorted({e.inflection_class for e in result["proposals"]})
                    ),
                    "singular_genitive": "|".join(
                        sorted(cells.get(_DIAGNOSTICS[0], ()))
                    ),
                    "plural_nominative": "|".join(
                        sorted(cells.get(_DIAGNOSTICS[1], ()))
                    ),
                    "review_note": note,
                }
            )
        records.append(
            {
                "lemma": lemma,
                "decision": status,
                "reason": reason,
                "automatic_assessment": {
                    "status": result["status"],
                    "reason": result["reason"],
                },
                "proposals": [asdict(e) for e in result["proposals"]],
                "accepted_entries": [asdict(e) for e in entries],
                "sources": sorted(item.sources),
                "lexical_tags": sorted(item.tags),
                "suffix_inference": inference,
                "references": item.references,
                "observations": item.observations,
                "reviews": decisions.get(lemma, []),
            }
        )
    keys = [_entry(row) for row in accepted]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate accepted entries")
    metadata = {
        "schema_version": "1.2",
        "candidate_lemmas": len(records),
        "accepted_entries": len(accepted),
        "accepted_lemmas": len({row["lemma"] for row in accepted}),
        "pending_lemmas": len(queue),
        "entries_by_decision": dict(Counter(row["decision"] for row in accepted)),
        "entries_by_class": dict(Counter(row["inflection_class"] for row in accepted)),
        "queue_by_reason": dict(Counter(row["reason"] for row in queue)),
        "inputs": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                raw / "kaikki/noun.jsonl.gz",
                raw / "kaikki/source.json",
                raw / "katag/source.json",
                seed,
                reviews,
            )
        },
        "sources": {
            name: json.loads((raw / name / "source.json").read_text(encoding="utf-8"))
            for name in ("kaikki", "katag")
        },
        "acceptance_rule": "Source-supported: unique compatible pattern with an informative observed form. Rule-inferred: productive default or suffix backoff without contradicting any observed form. Irregular allomorphs require two informative cells. Explicit reviews retain precedence.",
        "suffix_model": {
            "training_entries": suffix_model.training_entries,
            "minimum_support": suffix_model.min_support,
            "minimum_agreement": suffix_model.min_agreement,
            "note": "Agreement is a training vote proportion, not a calibrated probability of correctness.",
        },
        "review_process": "Assistant review of prioritized domain words recorded explicitly in the review CSV. Source-supported entries have not received individual expert review.",
        "files": {
            "nouns.csv": "Accepted entries ready for NounFST.from_csv; decision records distinguish source support from explicit review.",
            "review_queue.csv": "Pending lemmas with diagnostic forms and reasons; these entries are not loaded into the FST.",
            "proposals.jsonl.gz": "All proposals, raw record references, observations and review decisions, including conflicts overridden by review.",
        },
        "scope": "Common noun paradigms, productive-rule inference, source-evidenced stem alternations, stable vowel loans, plural-only nouns and ASCII abbreviations. Emphatic and literary plurals are analyzed. Proper names/multiword entries remain outside this common-noun module. No corpus-label ingestion or Hunspell.",
        "evaluation_note": "Source agreement is a construction check, not held-out accuracy. Seed/review evidence is development data.",
    }
    filename = metadata["sources"]["katag"]["raw_file"]
    path = raw / "katag" / filename
    metadata["inputs"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    names = raw / "kaikki/name.jsonl.gz"
    if names.exists():
        metadata["inputs"][str(names)] = hashlib.sha256(names.read_bytes()).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".noun-lexicon-", dir=destination.parent
    ) as temporary:
        staging = Path(temporary)
        for name, rows, columns in (
            (
                "nouns.csv",
                accepted,
                (*_FIELDS, "variants", "decision", "sources", "review_note"),
            ),
            (
                "review_queue.csv",
                queue,
                (
                    "lemma",
                    "reason",
                    "sources",
                    "proposed_classes",
                    "singular_genitive",
                    "plural_nominative",
                    "review_note",
                ),
            ),
        ):
            with (staging / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        with (
            (staging / "proposals.jsonl.gz").open("wb") as output,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=output, mtime=0
            ) as compressed,
        ):
            for record in records:
                compressed.write(
                    (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode("utf-8")
                )
        (staging / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_directory", type=Path)
    parser.add_argument("seed_csv", type=Path)
    parser.add_argument("reviews_csv", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    metadata = build_noun_lexicon(
        args.raw_directory, args.seed_csv, args.reviews_csv, args.destination
    )
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "candidate_lemmas",
                    "accepted_entries",
                    "accepted_lemmas",
                    "pending_lemmas",
                    "entries_by_decision",
                    "entries_by_class",
                    "queue_by_reason",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
