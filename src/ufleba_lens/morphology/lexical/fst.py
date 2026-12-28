"""Analyze and generate lexical word forms with source and adjective FSTs."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

from pyfoma import FST

from ufleba_lens.morphology.lexical.tags import CASE_TAGS, valid_word
from ufleba_lens.morphology.models import Decomposition, MorphAnalysis, Morpheme

_ADJECTIVE_ENDINGS = {
    "nominative": "ი",
    "genitive": "ი",
    "instrumental": "ი",
    "ergative": "მა",
    "dative": "",
    "adverbial": "",
    "vocative": "ო",
}

_STABLE_ADVERB_TAILS = ("ურ", "ულ", "ილ", "ივ", "ებ", "იან", "იერ", "ად")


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
                    *(f"+case={case}" for case in CASE_TAGS.values()),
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
                if (
                    not valid_word(row["lemma"])
                    or not row["reference"]
                    or not row["note"]
                ):
                    raise ValueError("Reviewed adjectives need a lemma and provenance")
                adjectives.append(row["lemma"])
            for row in reviewed["forms"]:
                if (
                    not all(valid_word(row[key]) for key in ("form", "lemma"))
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
