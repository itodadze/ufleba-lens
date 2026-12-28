"""Build lexical form resources from KATAG and Kaikki source records."""

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ufleba_lens.lexicon.importers import parse_tagging_line
from ufleba_lens.morphology.lexical.tags import (
    CASE_TAGS,
    SOURCE_PARTS_OF_SPEECH,
    features_from_tags,
    parse_katag_tag,
    pronoun_row_matches,
    valid_word,
)
from ufleba_lens.morphology.models import MorphAnalysis


def build_lexical(raw_directory, destination):
    raw, destination = Path(raw_directory), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    readings = defaultdict(list)
    adjectives = set()
    proper_names = set()
    attributes = {}
    files = []

    def add(word, analysis, reference):
        if valid_word(word) and valid_word(analysis.lemma):
            readings[(word, analysis)].append(reference)

    for path in sorted((raw / "kaikki").glob("*.jsonl.gz")):
        source_pos = path.name.removesuffix(".jsonl.gz")
        if source_pos not in SOURCE_PARTS_OF_SPEECH and source_pos not in {
            "conj",
            "verb",
            "noun",
        }:
            continue
        files.append(path)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                entry = json.loads(line)
                word = entry["word"]
                senses = entry.get("senses", [])
                participle = any(
                    "participle" in sense.get("tags", []) for sense in senses
                )
                if source_pos == "noun":
                    if any("noun-from-verb" in s.get("tags", []) for s in senses):
                        attributes[("noun", word)] = {
                            "verb_form": "verbal_noun",
                            "evidence": "source_supported",
                        }
                    continue
                if participle:
                    attributes[("adjective", word)] = {
                        "verb_form": "participle",
                        "evidence": "source_supported",
                    }
                if source_pos == "verb" and not participle:
                    continue
                positions = (
                    ("adjective",)
                    if source_pos == "verb"
                    else ("coordinating_conjunction", "subordinating_conjunction")
                    if source_pos == "conj"
                    else (SOURCE_PARTS_OF_SPEECH[source_pos],)
                )
                source_form_entry = any(
                    template.get("args", {}).get("2", "").endswith(" form")
                    for template in entry.get("head_templates", [])
                )
                headword = not source_form_entry and (
                    participle
                    or any(
                        not (
                            sense.get("form_of")
                            or sense.get("alt_of")
                            or {"form-of", "alt-of"} & set(sense.get("tags", []))
                        )
                        for sense in senses
                    )
                )
                reference = {
                    "source": "kaikki",
                    "raw_file": path.name,
                    "line": line_number,
                }
                if headword:
                    for pos in positions:
                        features = {"verb_form": "participle"} if participle else {}
                        if pos == "proper_noun":
                            proper_names.add(word)
                            features.update(case="nominative", number="singular")
                        add(word, MorphAnalysis.create(word, pos, features), reference)
                        if pos == "adjective" and re.fullmatch("[ა-ჰ]+", word):
                            adjectives.add(word)
                        for index, item in enumerate(entry.get("forms", []), 1):
                            tags = set(item.get("tags", []))
                            if source_pos == "pron" and not pronoun_row_matches(
                                word, tags
                            ):
                                continue
                            if tags & {
                                "archaic",
                                "romanization",
                                "table-tags",
                                "inflection-template",
                            } or any(tag.endswith("position") for tag in tags):
                                continue
                            cases = tags & set(CASE_TAGS.values())
                            if not cases:
                                continue
                            details = {**features, **features_from_tags(tags)}
                            for case in sorted(cases):
                                add(
                                    item.get("form"),
                                    MorphAnalysis.create(
                                        word, pos, {**details, "case": case}
                                    ),
                                    {**reference, "item": index},
                                )
                else:
                    for sense in senses:
                        tags = sense.get("tags", [])
                        cases = set(tags) & set(CASE_TAGS.values())
                        for target in sense.get("form_of", []):
                            if not cases or not valid_word(target.get("word")):
                                continue
                            for pos in positions:
                                for case in sorted(cases):
                                    add(
                                        word,
                                        MorphAnalysis.create(
                                            target["word"],
                                            pos,
                                            {**features_from_tags(tags), "case": case},
                                        ),
                                        reference,
                                    )
    manifest = json.loads((raw / "katag/source.json").read_text())
    filename = manifest["raw_file"]
    if Path(filename).name != filename:
        raise ValueError("Unsafe KATAG filename")
    files.append(raw / "katag" / filename)
    with gzip.open(files[-1], "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            for item, (word, tag, lemma) in enumerate(parse_tagging_line(line), 1):
                decoded = parse_katag_tag(tag, lemma, proper_names)
                if decoded:
                    pos, features = decoded
                    add(
                        word,
                        MorphAnalysis.create(lemma, pos, features),
                        {
                            "source": "katag",
                            "raw_file": filename,
                            "line": line_number,
                            "item": item,
                            "tag": tag,
                        },
                    )
                    if (
                        pos == "adjective"
                        and features.get("case") == "nominative"
                        and re.fullmatch("[ა-ჰ]+", lemma)
                    ):
                        adjectives.add(lemma)
    # A participial suffix needs an independently attested masdar. Final
    # letters alone must not turn every adjective into a participle.
    for lemma in adjectives:
        for ending, replacements in (
            ("ებული", ("ება",)),
            ("ილი", ("ა",)),
            ("ული", ("ა", "ვა")),
        ):
            if lemma.endswith(ending) and any(
                ("noun", lemma[: -len(ending)] + suffix) in attributes
                for suffix in replacements
            ):
                attributes.setdefault(
                    ("adjective", lemma),
                    {"verb_form": "participle", "evidence": "rule_inferred"},
                )
    for (word, a), references in list(readings.items()):
        attribute = attributes.get((a.part_of_speech, a.lemma))
        if attribute and not a.feature("verb_form"):
            enriched = replace(
                a,
                features=tuple(
                    sorted(
                        {
                            **dict(a.features),
                            "verb_form": attribute["verb_form"],
                        }.items()
                    )
                ),
                evidence=attribute["evidence"],
            )
            readings[(word, enriched)].extend(references)
    metadata = {
        "schema_version": "1.0",
        "readings": len(readings),
        "written_forms": len({word for word, _ in readings}),
        "adjective_lemmas": len(adjectives),
        "proper_name_lemmas": len(proper_names),
        "nominal_attributes": dict(
            Counter(value["verb_form"] for value in attributes.values())
        ),
        "readings_by_pos": dict(Counter(a.part_of_speech for _, a in readings)),
        "inputs": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
        },
        "source_metadata": {
            name: json.loads((raw / name / "source.json").read_text())
            for name in ("kaikki", "katag")
        },
        "notes": [
            "Attributive adjective case rules are inferred and tagged usage=attributive; they do not copy number from a head noun.",
            "Pronoun/numeral/proper-name irregular forms retain source analyses. Composite source tags are not promoted to bare lexical readings.",
            "Participle derivation keeps adjective citation forms. Unspecified grammatical features are omitted.",
            "Proper-name lemma/inflection conventions are source-dependent; no vowel-name heuristic is imposed on every place/person name.",
            "Shared personal/deictic pronoun tables are filtered by person/family; explicit form entries are not promoted to new headwords.",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lexical-", dir=destination.parent) as temp:
        staging = Path(temp)
        with (
            (staging / "forms.jsonl.gz").open("wb") as out,
            gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as compressed,
        ):
            for (word, analysis), refs in sorted(
                readings.items(),
                key=lambda item: (
                    item[0][0],
                    item[0][1].lemma,
                    item[0][1].part_of_speech,
                    str(item[0][1].features),
                ),
            ):
                row = {"form": word, **analysis.to_dict(), "sources": refs}
                compressed.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
        (staging / "adjectives.json").write_text(
            json.dumps(sorted(adjectives), ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (staging / "attributes.json").write_text(
            json.dumps(
                [
                    {"lemma": lemma, "part_of_speech": pos, **details}
                    for (pos, lemma), details in sorted(attributes.items())
                ],
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (staging / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return metadata
