"""Unified morphology with evidence-checked bound postpositions and copulas.

No suffix is split unless an underlying nominal analysis can be established.
The original token is preserved and segmented surfaces concatenate exactly.
Restoring a suppressed case marker changes the lookup form, not the input text.
This module generates morphological candidates; it does not infer syntactic
dependencies, resolve pronouns, or select a single reading from sentence context.
"""

import re
from dataclasses import replace
from pathlib import Path

from ufleba_lens.morphology.decomposition import attach, merge
from ufleba_lens.morphology.lexical import LexicalFST
from ufleba_lens.morphology.models import (
    Decomposition,
    MorphAnalysis,
    Morpheme,
    SurfaceComponent,
)
from ufleba_lens.morphology.nouns.fst import NounFST
from ufleba_lens.morphology.verbs.fst import VerbFST
from ufleba_lens.text import tokenize

_NOMINAL = {"noun", "proper_noun", "pronoun", "numeral", "adjective"}
_POSTPOSITIONS = {
    "ში": ("dative", ("", "ს")),
    "ზე": ("dative", ("", "ს")),
    "თან": ("dative", ("", "ს")),
    "თვის": ("genitive", ("",)),
    "გან": ("genitive", ("",)),
    "კენ": ("genitive", ("",)),
    "ებრ": ("genitive", ("",)),
    "ადმი": ("genitive", ("",)),
    "დან": ("instrumental", ("თ", "თი")),
    "მდე": ("adverbial", ("დ",)),
    "თანავე": ("dative", ("",)),
}
_DETERMINERS = {
    "ნებისმიერი",
    "ყოველგვარი",
    "ასეთი",
    "ისეთი",
    "რამე",
    "ერთ-ერთი",
    "ყველა",
    "ყოველი",
    "ზოგი",
    "ზოგიერთი",
    "რომელიმე",
    "თითოეული",
}
_DIGIT = r"\d+(?:[.,]\d+)*(?:[-–]\d+)?%?"
_INFLECTED_NUMBER = re.compile(rf"({_DIGIT})(?:-(ის|ს|ით|ად|მა|ო))?\Z")
_NUMBER_CASES = {
    "ის": "genitive",
    "ს": "dative",
    "ით": "instrumental",
    "ად": "adverbial",
    "მა": "ergative",
    "ო": "vocative",
}
_RANK = {
    "reviewed": 7,
    "manual_review": 7,
    "seed_review": 7,
    "source_supported": 6,
    "source_warning": 4,
    "rule_inferred": 3,
    "source_form_of": 2,
    "source_spelling_variant": 1,
}


class MorphologyAnalyzer:
    def __init__(self, nouns: NounFST, verbs: VerbFST, lexical: LexicalFST):
        self.nouns, self.verbs, self.lexical = nouns, verbs, lexical

    @classmethod
    def from_project(cls, root: str | Path):
        root = Path(root)
        return cls(
            NounFST.from_csv(root / "data/fst/expanded/nouns.csv"),
            VerbFST.from_directory(root / "data/fst/verbs/expanded"),
            LexicalFST.from_directory(
                root / "data/fst/lexical",
                reviews=root / "data/fst/lexical_reviews.json",
            ),
        )

    def _nominals(self, form, lexical_readings=None):
        result = []
        for reading in self.nouns.analyze(form):
            analysis = MorphAnalysis.create(
                reading.lemma,
                "noun",
                {"case": reading.case, "number": reading.number},
                evidence=reading.evidence,
                source="noun_fst",
                lemma_convention="nominal_citation",
                decompositions=self.nouns.decompose(form, reading),
            )
            result.append(analysis)
            attribute = self.lexical.attributes.get(("noun", reading.lemma))
            if attribute:
                result.append(
                    replace(
                        analysis,
                        features=tuple(
                            sorted(
                                {
                                    **dict(analysis.features),
                                    "verb_form": attribute["verb_form"],
                                }.items()
                            )
                        ),
                        evidence="rule_inferred"
                        if attribute["evidence"] == "rule_inferred"
                        else analysis.evidence,
                    )
                )
        if lexical_readings is None:
            lexical_readings = self.lexical.analyze(form)
        result.extend(
            replace(a, decompositions=self.lexical.decompose(form, a))
            for a in lexical_readings
            if a.part_of_speech in _NOMINAL
        )
        result.extend(
            replace(a, part_of_speech="determiner", source="determiner_rule")
            for a in list(result)
            if a.part_of_speech in {"adjective", "pronoun"} and a.lemma in _DETERMINERS
        )
        return result

    def _atomic(self, form):
        lexical_readings = self.lexical.analyze(form)
        result = self._nominals(form, lexical_readings)
        result.extend(
            replace(a, decompositions=self.lexical.decompose(form, a))
            for a in lexical_readings
            if a.part_of_speech not in _NOMINAL
        )
        for reading in self.verbs.analyze(form):
            f = reading.features
            features = {
                "verb_form": "finite",
                "screeve": f.screeve,
                "person": f.person,
                "number": f.number,
                "mood": f.mood,
                "inverted": f.inverted,
            }
            prefix = (
                "indirect_object"
                if f.object_role == "indirect_object"
                else "direct_object"
                if f.object_role == "direct_object"
                else "object"
            )
            features.update(
                {
                    prefix + "_person": f.object_person,
                    prefix + "_number": f.object_number,
                }
            )
            analysis = MorphAnalysis.create(
                reading.lemma,
                "verb",
                features,
                evidence=reading.evidence,
                source="verb_fst",
                lemma_convention=reading.lemma_convention,
                lemma_evidence=reading.lemma_evidence,
                decompositions=self.verbs.decompose(form, reading),
            )
            result.append(analysis)
            # Copulas and ability modals can be auxiliaries or lexical verbs;
            # sentence syntax must choose the actual use.
            if reading.lemma in {"ყოფნა", "შეძლება"}:
                result.append(replace(analysis, part_of_speech="auxiliary_verb"))
        if form == "უნდა":
            result.append(
                MorphAnalysis.create(
                    "უნდა",
                    "auxiliary_verb",
                    source="modal_rule",
                    evidence="reviewed",
                )
            )
        numeric = _INFLECTED_NUMBER.fullmatch(form)
        if numeric:
            parts = (Morpheme(numeric[1], "stem", "numeric_stem"),)
            if numeric[2]:
                parts += (
                    Morpheme("-", "linker", "orthographic_linker"),
                    Morpheme(numeric[2], "suffix", _NUMBER_CASES[numeric[2]]),
                )
            result.append(
                MorphAnalysis.create(
                    numeric[1],
                    "numeral",
                    {"number": "singular", "case": _NUMBER_CASES.get(numeric[2])},
                    evidence="rule_inferred",
                    source="numeric_rule",
                    decompositions=(Decomposition(parts, "numeric_rule"),),
                )
            )
        elif len(form) == 1 and not form.isalnum():
            result.append(
                MorphAnalysis.create(
                    form,
                    "punctuation",
                    source="punctuation_rule",
                    evidence="rule_inferred",
                )
            )
        return result

    def _analyze(self, form, depth):
        result = self._atomic(form)
        # Copula + additive clitic + postposition require three composition
        # levels. Every recursive step removes a nonempty suffix.
        if depth >= 3:
            return result
        for suffix, (case, restorations) in _POSTPOSITIONS.items():
            if not form.endswith(suffix) or len(form) <= len(suffix):
                continue
            prefix = form[: -len(suffix)]
            for restoration in restorations:
                for a in self._nominals(prefix + restoration):
                    if a.feature("case") != case:
                        continue
                    components = (
                        SurfaceComponent(prefix, a.lemma, a.part_of_speech),
                        SurfaceComponent(suffix, suffix, "adposition"),
                    )
                    features = {**dict(a.features), "postposition": suffix}
                    result.append(
                        replace(
                            a,
                            features=tuple(sorted(features.items())),
                            components=components,
                            source="bound_postposition",
                            decompositions=attach(
                                a,
                                prefix,
                                Morpheme(
                                    suffix, "postposition", case + "_postposition"
                                ),
                                "postposition",
                            ),
                        )
                    )
        # Bound third-person copula, as in ვალდებული+ა or ნივთში+ა.
        if form.endswith("ა") and len(form) > 2:
            # Additive -ც has a linking ა before the bound copula: კარგიცაა.
            linked = form.endswith("ცაა")
            prefix = form[:-2] if linked else form[:-1]
            for a in self._analyze(prefix, depth + 1):
                if a.part_of_speech not in _NOMINAL:
                    continue
                components = a.components or (
                    SurfaceComponent(prefix, a.lemma, a.part_of_speech),
                )
                features = {
                    **dict(a.features),
                    "copula_person": 3,
                    "copula_number": "singular",
                    "copula_screeve": "present",
                }
                result.append(
                    replace(
                        a,
                        features=tuple(sorted(features.items())),
                        components=components
                        + (
                            SurfaceComponent(
                                "აა" if linked else "ა", "ყოფნა", "auxiliary_verb"
                            ),
                        ),
                        source="bound_copula",
                        decompositions=attach(
                            a,
                            prefix,
                            Morpheme(
                                "აა" if linked else "ა",
                                "copula",
                                "third_person_present",
                            ),
                            "copula",
                        ),
                    )
                )
        # Additive clitic on lexical words or bound postpositional constructions.
        if form.endswith("ც") and len(form) > 1:
            alternatives = [(form[:-1], "ც")]
            if form.endswith("აც") and len(form) > 2:
                alternatives.append((form[:-2], "აც"))
            for prefix, ending in alternatives:
                for a in self._analyze(prefix, depth + 1):
                    if a.part_of_speech not in _NOMINAL or a.feature("clitic"):
                        continue
                    components = a.components or (
                        SurfaceComponent(prefix, a.lemma, a.part_of_speech),
                    )
                    features = {**dict(a.features), "clitic": "additive"}
                    result.append(
                        replace(
                            a,
                            features=tuple(sorted(features.items())),
                            components=components
                            + (SurfaceComponent(ending, "ც", "particle"),),
                            source="bound_clitic",
                            decompositions=attach(
                                a,
                                prefix,
                                Morpheme(ending, "clitic", "additive"),
                                "additive",
                            ),
                        )
                    )
        return result

    def analyze_word(
        self, form: str, *, part_of_speech: str | None = None, **known_features
    ) -> tuple[MorphAnalysis, ...]:
        if not isinstance(form, str):
            raise TypeError("form must be a string")
        if not form or any(c.isspace() for c in form):
            return ()
        candidates = {}
        for a in self._analyze(form, 0):
            if part_of_speech is not None and a.part_of_speech != part_of_speech:
                continue
            if a.components and "".join(c.form for c in a.components) != form:
                raise ValueError("Internal segmentation alignment error")
            if any(d.surface != form for d in a.decompositions):
                raise ValueError("Internal morpheme alignment error")
            if any(
                a.feature(name) not in (None, value)
                for name, value in known_features.items()
            ):
                continue
            previous = candidates.get(a)
            if previous is None:
                candidates[a] = a
            else:
                best = (
                    a
                    if _RANK.get(a.evidence, 0) > _RANK.get(previous.evidence, 0)
                    else previous
                )
                candidates[a] = replace(
                    best,
                    decompositions=merge(previous.decompositions, a.decompositions),
                )
        return tuple(
            sorted(
                candidates.values(),
                key=lambda a: (
                    a.part_of_speech,
                    a.lemma,
                    str(a.features),
                    str(a.components),
                ),
            )
        )

    def analyze_text(self, text: str) -> list[dict]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [
            {
                "form": token.form,
                "start": token.start,
                "end": token.end,
                "analyses": [a.to_dict() for a in self.analyze_word(token.form)],
            }
            for token in tokenize(text)
        ]

    def generate(self, lemma, part_of_speech, **features):
        if part_of_speech == "noun":
            postposition = features.pop("postposition", None)
            copula = features.pop("copula", False)
            clitic = features.pop("clitic", False)
            if postposition:
                if postposition not in _POSTPOSITIONS:
                    raise ValueError("Unsupported postposition")
                case = _POSTPOSITIONS[postposition][0]
                if features.get("case", case) != case:
                    raise ValueError("Postposition and case disagree")
                features["case"] = case
            forms = self.nouns.generate(lemma, **features)
            generated = set()
            for word in forms:
                if postposition in {"ში", "ზე", "თან"}:
                    keep_s = (
                        postposition == "თან" and len(word) > 1 and word[-2] in "აეიოუ"
                    )
                    if not word.endswith("ს"):
                        continue
                    word = (word if keep_s else word[:-1]) + postposition
                elif postposition == "დან":
                    if word.endswith("თი"):
                        word = word[:-2]
                    elif word.endswith("თ"):
                        word = word[:-1]
                    else:
                        continue
                    word += "დან"
                elif postposition == "მდე":
                    if not word.endswith("დ"):
                        continue
                    word = word[:-1] + "მდე"
                elif postposition:
                    word += postposition
                if clitic:
                    word += "ც" if word[-1] in "აეიოუ" else "აც"
                if copula:
                    word += "აა" if clitic else "ა"
                generated.add(word)
            return tuple(sorted(generated))
        if part_of_speech == "verb":
            return self.verbs.generate(lemma, **features)
        return self.lexical.generate(lemma, part_of_speech, **features)
