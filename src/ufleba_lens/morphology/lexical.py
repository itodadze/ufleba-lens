"""Other-POS FST, attributive-adjective cases and adjective-to-adverb derivation.

KATAG nominals are decoded only when their case/number slots are explicit.
Compound tags are not misread as bare words. Kaikki supplies irregular pronoun,
numeral and proper-name forms; derivational participles retain their own adjective
citation form rather than becoming a finite-verb lemma. Adjective rules describe
attributive forms, not noun-like substantivization or sentence-level agreement.
"""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from pyfoma import FST

from ufleba_lens.lexicon.importers import parse_tagging_line
from ufleba_lens.morphology.models import Decomposition, MorphAnalysis, Morpheme

_CASES = dict(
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
    )
)
_POS = {
    "adj": "adjective",
    "adv": "adverb",
    "pron": "pronoun",
    "num": "numeral",
    "name": "proper_noun",
    "det": "determiner",
    "particle": "particle",
    "postp": "adposition",
    "prep": "adposition",
    "intj": "interjection",
    "symbol": "symbol",
}
_PERSON = {"first-person": 1, "second-person": 2, "third-person": 3}
_ADJECTIVE_ENDINGS = {
    "nominative": "ი",
    "genitive": "ი",
    "instrumental": "ი",
    "ergative": "მა",
    "dative": "",
    "adverbial": "",
    "vocative": "ო",
}
# These productive stem tails are stable before adverbial -ად. Ambiguous
# syncope classes (წითელი -> წითლად, მაღალი -> მაღლად) need source evidence.
_STABLE_ADVERB_TAILS = ("ურ", "ულ", "ილ", "ივ", "ებ", "იან", "იერ", "ად")
_PERSONAL_HEADS = {
    "მე": (1, "singular"),
    "შენ": (2, "singular"),
    "ჩვენ": (1, "plural"),
    "თქვენ": (2, "plural"),
    "ის": (3, None),
    "იგი": (3, None),
    "ისინი": (3, "plural"),
    "იგინი": (3, "plural"),
}


def _pronoun_row_matches(headword, tags):
    """The l-self template repeats OTHER pronouns, not only this headword."""
    features = _features(tags)
    if headword in _PERSONAL_HEADS:
        person, number = _PERSONAL_HEADS[headword]
        return (
            features.get("person") == person
            and (number is None or features.get("number") == number)
            and not {"proximal", "distal"} & tags
        )
    if headword in {"ეს", "ესენი", "ეგ", "ეგენი"}:
        family = "proximal" if headword.startswith("ეს") else "distal"
        return family in tags and (
            headword in {"ეს", "ეგ"} or features.get("number") == "plural"
        )
    return True


def _word(value):
    return (
        isinstance(value, str)
        and bool(value)
        and not any(c.isspace() for c in value)
        and value not in {"-", "?", "_", "<unknown>", "UNKNOWN"}
    )


def _features(tags):
    features = {}
    tags = set(tags)
    for category, values in (("number", {"singular", "plural"}),):
        matching = tags & values
        if len(matching) == 1:
            features[category] = next(iter(matching))
    people = tags & _PERSON.keys()
    if len(people) == 1:
        features["person"] = _PERSON[next(iter(people))]
    if "participle" in tags:
        features["verb_form"] = "participle"
    return features


def _katag(tag, lemma, proper_names):
    if ":" in tag:
        return None
    kind = tag[:1]
    features = {}
    if kind == "J":
        pos = "adjective"
        match = re.fullmatch(r"J([SP])([NEDGIAVU])", tag)
    elif kind in {"P", "M"}:
        pos = "pronoun" if kind == "P" else "numeral"
        match = re.search(r"([SP])([NEDGIAV])$", tag)
        if kind == "P":
            person = re.match(r"PP([123])", tag)
            if person:
                features["person"] = int(person[1])
    elif kind == "N" and lemma in proper_names:
        pos = "proper_noun"
        match = re.fullmatch(r"N([SP])([NEDGIAV])", tag)
    else:
        pos = {"R": "adverb", "X": "particle", "Y": "punctuation"}.get(kind)
        pos = {
            "CC": "coordinating_conjunction",
            "CS": "subordinating_conjunction",
            "II": "adposition",
            "IJ": "interjection",
            "UU": "interjection",
            "AUX": "auxiliary_verb",
        }.get(tag, pos)
        return (pos, features) if pos else None
    if match:
        features["number"] = "singular" if match[1] == "S" else "plural"
        if match[2] in _CASES:
            features["case"] = _CASES[match[2]]
        elif match[2] == "U":
            features["usage"] = "attributive_oblique"
    return pos, features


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
        if _word(word) and _word(analysis.lemma):
            readings[(word, analysis)].append(reference)

    for path in sorted((raw / "kaikki").glob("*.jsonl.gz")):
        source_pos = path.name.removesuffix(".jsonl.gz")
        if source_pos not in _POS and source_pos not in {"conj", "verb", "noun"}:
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
                    else (_POS[source_pos],)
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
                            if source_pos == "pron" and not _pronoun_row_matches(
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
                            cases = tags & set(_CASES.values())
                            if not cases:
                                continue
                            details = {**features, **_features(tags)}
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
                        cases = set(tags) & set(_CASES.values())
                        for target in sense.get("form_of", []):
                            if not cases or not _word(target.get("word")):
                                continue
                            for pos in positions:
                                for case in sorted(cases):
                                    add(
                                        word,
                                        MorphAnalysis.create(
                                            target["word"],
                                            pos,
                                            {**_features(tags), "case": case},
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
                decoded = _katag(tag, lemma, proper_names)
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


def _literal(text):
    return "".join("\\" + char for char in text)


class LexicalFST:
    def __init__(self, forms=(), adjectives=(), attributes=()):
        grammar = defaultdict(list)
        self.attributes = {
            (r["part_of_speech"], r["lemma"]): {
                k: v for k, v in r.items() if k not in {"part_of_speech", "lemma"}
            }
            for r in attributes
        }
        self._readings = {}
        self._generation = defaultdict(list)
        self._decompositions = defaultdict(set)
        derived_adverbs = set()
        attested_adverbs = set()
        for i, (word, analysis) in enumerate(forms):
            if analysis.part_of_speech == "adverb":
                attested_adverbs.add(word)
            key = f"f{i}"
            grammar["Start"].append(((_literal(key), _literal(word)), "#"))
            self._readings[key] = analysis
            self._generation[(analysis.lemma, analysis.part_of_speech)].append(
                (key, analysis)
            )
        for i, lemma in enumerate(sorted(set(adjectives))):
            if lemma.endswith("ი") and len(lemma) > 1 and lemma[-2] not in "აეიოუ":
                stem = lemma[:-1]
                endings = _ADJECTIVE_ENDINGS
            elif lemma.endswith(tuple("აეოუ")):
                stem = lemma
                endings = {
                    case: "" for case in _ADJECTIVE_ENDINGS if case != "vocative"
                }
            else:
                continue
            prefix = f"a{i}"
            base_state = "adj_consonant" if stem != lemma else "adj_vowel"
            adverb_ending = "ად" if stem != lemma else "დ"
            allows_adverb = (
                stem == lemma
                or stem.endswith(_STABLE_ADVERB_TAILS)
                or stem + adverb_ending in attested_adverbs
            )
            # A shared suffix state must not expose derived-adverb transitions
            # to adjectives for which that derivation was deliberately withheld.
            state = base_state + ("_derived" if allows_adverb else "_plain")
            grammar["Start"].append(((_literal(prefix), _literal(stem)), state))
            for case, ending in endings.items():
                edge = ((f"+case={case}", _literal(ending)), "#")
                if edge not in grammar[state]:
                    grammar[state].append(edge)
                key = prefix + f"+case={case}"
                a = MorphAnalysis.create(
                    lemma,
                    "adjective",
                    {
                        "case": case,
                        "number": "singular",
                        "usage": "attributive",
                        "verb_form": self.attributes.get(("adjective", lemma), {}).get(
                            "verb_form"
                        ),
                    },
                    evidence="rule_inferred",
                )
                self._readings[key] = a
                self._generation[(lemma, "adjective")].append((key, a))
                parts = (Morpheme(stem, "stem", "attributive_adjective_stem"),)
                if ending:
                    parts += (Morpheme(ending, "suffix", case),)
                self._decompositions[(stem + ending, a)].add(
                    Decomposition(parts, base_state, "rule_inferred")
                )
            # Distinguish bare attributive case from derived adverbs:
            # კარგ კაცად / კარგად; მწვანე / მწვანედ.
            ending = adverb_ending
            if not allows_adverb:
                continue
            edge = (("+derived_adverb", _literal(ending)), "#")
            if edge not in grammar[state]:
                grammar[state].append(edge)
            word = stem + ending
            key = prefix + "+derived_adverb"
            a = MorphAnalysis.create(
                word,
                "adverb",
                {"derived_from": lemma},
                evidence="rule_inferred",
                source="adjective_derivation",
            )
            self._readings[key] = a
            self._generation[(word, "adverb")].append((key, a))
            self._decompositions[(word, a)].add(
                Decomposition(
                    (
                        Morpheme(stem, "stem", "adjective_stem"),
                        Morpheme(ending, "suffix", "adverbial_derivation"),
                    ),
                    "adjective_to_adverb",
                    "rule_inferred",
                )
            )
            derived_adverbs.add(word)
        self.derived_adverbs = frozenset(derived_adverbs)
        if not grammar:
            raise ValueError("Empty lexical inventory")
        self._fst = (
            FST.rlg(
                dict(grammar),
                "Start",
                multichar_symbols=[
                    *(f"+case={case}" for case in _CASES.values()),
                    "+derived_adverb",
                ],
            )
            .epsilon_remove()
            .determinize()
            .minimize()
        )

    @classmethod
    def from_directory(cls, directory, *, reviews=None):
        directory = Path(directory)
        forms = []
        with gzip.open(directory / "forms.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                forms.append(
                    (
                        row["form"],
                        MorphAnalysis.create(
                            row["lemma"],
                            row["part_of_speech"],
                            row["features"],
                            evidence=row["evidence"],
                        ),
                    )
                )
        adjectives = json.loads((directory / "adjectives.json").read_text())
        if reviews is not None:
            reviewed = json.loads(Path(reviews).read_text(encoding="utf-8"))
            if reviewed.get("schema_version") != "1.0":
                raise ValueError("Expected version 1.0 lexical reviews")
            for row in reviewed["adjectives"]:
                if not _word(row["lemma"]) or not row["reference"] or not row["note"]:
                    raise ValueError("Reviewed adjectives need a lemma and provenance")
                adjectives.append(row["lemma"])
            for row in reviewed["forms"]:
                if (
                    not all(_word(row[key]) for key in ("form", "lemma"))
                    or not row["reference"]
                    or not row["note"]
                ):
                    raise ValueError("Reviewed forms need valid words and provenance")
                forms.append(
                    (
                        row["form"],
                        MorphAnalysis.create(
                            row["lemma"],
                            row["part_of_speech"],
                            row["features"],
                            evidence="reviewed",
                            source="lexical_review",
                        ),
                    )
                )
        attributes = directory / "attributes.json"
        return cls(
            forms,
            adjectives,
            json.loads(attributes.read_text()) if attributes.exists() else (),
        )

    def analyze(self, word):
        return tuple(
            sorted(
                {self._readings[key] for key in self._fst.analyze(word)},
                key=lambda a: (a.lemma, a.part_of_speech, str(a.features)),
            )
        )

    def decompose(self, word, reading):
        """Explain adjective/derived-adverb paths; lexical interiors stay opaque."""
        return tuple(sorted(self._decompositions.get((word, reading), ()), key=repr))

    def generate(self, lemma, part_of_speech, **features):
        forms = set()
        for key, a in self._generation.get((lemma, part_of_speech), ()):
            if all(a.feature(name) == value for name, value in features.items()):
                forms.update(self._fst.generate(key))
        return tuple(sorted(forms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = build_lexical(args.raw, args.output)
    print(
        json.dumps(
            {
                k: metadata[k]
                for k in (
                    "readings",
                    "written_forms",
                    "adjective_lemmas",
                    "readings_by_pos",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
