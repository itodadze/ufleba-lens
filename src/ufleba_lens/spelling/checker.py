"""Hybrid spelling proposals: Levenshtein + word n-grams + FST grammar rules.

Unknown dictionary membership is not proof of a typo. Suggestions are proposals;
the source text is never rewritten automatically. Raw training text supplies
context statistics, not a lookup table of error->answer pairs.
"""

import gzip
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from ufleba_lens.corpus import load_corpus
from ufleba_lens.lexicon.grammar import LEXICON_PATH, load_lexicon, validate_inventory
from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.nouns.fst import CASES, NUMBERS, realizations
from ufleba_lens.morphology.verbs.fst import rule_forms
from ufleba_lens.paths import CORPUS_PATH
from ufleba_lens.spelling.dependencies import resolve_dependencies
from ufleba_lens.spelling.distance import CandidateIndex, levenshtein
from ufleba_lens.spelling.grammar import GrammarChecker
from ufleba_lens.spelling.language_model import NgramModel
from ufleba_lens.spelling.lexical_reviews import load_reviews
from ufleba_lens.spelling.models import CheckResult, Issue, Suggestion
from ufleba_lens.spelling.numerals import cardinal_cases
from ufleba_lens.text import normalize, tokenize

_WORD = re.compile(r"[ა-ჰ]{2,40}\Z")
_WEAK = {"source_spelling_variant", "source_form_of"}


def _restore_case(word, original):
    if original.isupper():
        return word.upper()
    if original[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


class SpellChecker:
    def __init__(
        self,
        morphology,
        index,
        language_model,
        *,
        max_distance=2,
        max_suggestions=5,
        accepted_forms=(),
        rejected_forms=(),
        grammar_lexicon=None,
    ):
        if max_distance not in (1, 2) or type(max_distance) is not int:
            raise ValueError("max_distance must be 1 or 2")
        if type(max_suggestions) is not int or max_suggestions < 1:
            raise ValueError("max_suggestions must be positive")
        self.morphology, self.index, self.language_model = (
            morphology,
            index,
            language_model,
        )
        self.max_distance, self.max_suggestions = max_distance, max_suggestions
        self.accepted_forms = frozenset(normalize(w) for w in accepted_forms)
        self.rejected_forms = frozenset(normalize(w) for w in rejected_forms)
        if self.accepted_forms & self.rejected_forms:
            raise ValueError("A spelling cannot be both accepted and rejected")
        self.grammar = GrammarChecker(morphology, lexicon=grammar_lexicon)
        self._lookup = lru_cache(maxsize=20000)(morphology.analyze_word)
        self.metadata = {}

    @classmethod
    def from_project(cls, root, *, morphology=None, cache_index=True):
        root = Path(root)
        grammar_lexicon = load_lexicon(root / LEXICON_PATH)
        morphology = morphology or MorphologyAnalyzer.from_project(root)
        frame_audit = validate_inventory(grammar_lexicon, morphology.verbs)
        corpus = load_corpus(root / CORPUS_PATH)
        review_file = root / "data/spelling/lexical_reviews.json"
        accepted, rejected = load_reviews(review_file)
        sentences = [[t.form for t in tokenize(s["text"])] for s in corpus["sentences"]]
        model = NgramModel(sentences)
        # Cache safe JSON data, never a Python pickle or executable object.
        inputs = [
            root / CORPUS_PATH,
            root / "data/lexicon/forms.jsonl.gz",
            root / "data/fst/expanded/nouns.csv",
            root / "data/fst/verbs/expanded/rules.csv",
            Path(__file__),
            Path(__file__).with_name("distance.py"),
            Path(__file__).with_name("lexical_reviews.py"),
            review_file,
            root / LEXICON_PATH,
            root / "src/ufleba_lens/lexicon/grammar.py",
        ]
        inputs.extend((root / "src/ufleba_lens/morphology").rglob("*.py"))
        inputs.append(root / "src/ufleba_lens/text.py")
        fingerprints = {
            str(
                p.relative_to(root.resolve())
                if p.is_absolute() and p.is_relative_to(root.resolve())
                else p
            ): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs
        }
        signature = hashlib.sha256(
            json.dumps(fingerprints, sort_keys=True).encode()
        ).hexdigest()
        cache = root / ".cache/spelling" / (signature + ".json.gz")
        index = None
        if cache_index and cache.exists():
            try:
                index = CandidateIndex.load(cache)
            except (OSError, ValueError, TypeError, KeyError):
                index = None
        if index is None:
            words = set()
            with gzip.open(
                root / "data/lexicon/forms.jsonl.gz", "rt", encoding="utf-8"
            ) as stream:
                for line in stream:
                    word = normalize(json.loads(line)["form"])
                    if _WORD.fullmatch(word):
                        words.add(word)
            lemmas = {
                c["lemma"]
                for s in corpus["sentences"]
                for t in s["tokens"]
                for c in t["components"]
                if c["part_of_speech"] == "noun"
            }
            for entry in morphology.nouns.entries:
                if entry.evidence == "source_spelling_variant" or (
                    entry.lemma not in lemmas
                    and entry.evidence not in {"manual_review", "seed_review"}
                ):
                    continue
                for case in CASES:
                    for number in NUMBERS:
                        words.update(
                            w
                            for w in realizations(entry, case=case, number=number)
                            if _WORD.fullmatch(w)
                        )
            for rule in morphology.verbs.rules:
                words.update(
                    item.form for item in rule_forms(rule) if _WORD.fullmatch(item.form)
                )
            words.update(
                w for w in morphology.lexical.derived_adverbs if _WORD.fullmatch(w)
            )
            words.update(accepted)
            words.difference_update(rejected)
            index = CandidateIndex(words)
            if cache_index:
                index.save(cache)
        checker = cls(
            morphology,
            index,
            model,
            accepted_forms=accepted,
            rejected_forms=rejected,
            grammar_lexicon=grammar_lexicon,
        )
        checker.metadata = {
            "grammar_inventory": frame_audit,
            "training_sentences": model.sentences,
            "context_vocabulary": len(model.vocabulary),
            "candidate_words": len(index.words),
            "reviewed_accepted_forms": len(accepted),
            "reviewed_rejected_forms": len(rejected),
            "inputs": fingerprints,
            "note": "Small domain-corpus n-gram baseline; source text may contain preserved spelling noise. Dictionary forms and FST domain paradigms supply candidates. No evaluation correction pairs are loaded.",
            "ranking": "Spelling: edit distance first, n-gram context breaks ties. Grammar: constrained inflections ranked by context and edit cost.",
            "implementation_inputs": {
                str(
                    p.relative_to(root.resolve()) if p.is_absolute() else p
                ): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (root / "src/ufleba_lens/spelling").rglob("*.py")
            },
        }
        return checker

    def readings(self, word):
        word = normalize(word)
        return () if word in self.rejected_forms else self._lookup(word)

    def rank(self, tokens, index, candidates, *, require_morphology=False):
        original = normalize(tokens[index].form)
        words = [normalize(t.form) for t in tokens]
        scored = []
        for candidate in sorted(set(candidates)):
            candidate = normalize(candidate)
            if candidate == original or candidate in self.rejected_forms:
                continue
            distance = levenshtein(original, candidate)
            gain = self.language_model.replacement_gain(words, index, candidate)
            frequency = self.language_model.counts[0][(candidate,)]
            score = gain - 1.5 * distance + 0.15 * math.log1p(frequency)
            scored.append((score, candidate, distance, gain))
        # The small domain LM must not let frequent case forms outrank a closer
        # typo repair. For spelling, distance is primary and context breaks ties.
        # Grammar candidates already satisfy an explicit grammatical constraint.
        scored.sort(
            key=lambda item: (
                (item[2], -item[0], item[1])
                if require_morphology
                else (-item[0], item[2], item[1])
            )
        )
        selected = []
        # Rank cheap evidence first; cap expensive FST checks on broad radii.
        for score, candidate, distance, gain in scored[:40]:
            if require_morphology:
                analyses = self.readings(candidate)
                if candidate not in self.accepted_forms and not any(
                    a.evidence not in _WEAK for a in analyses
                ):
                    continue
            selected.append(
                Suggestion(
                    _restore_case(candidate, tokens[index].form),
                    round(score, 6),
                    distance,
                    round(gain, 6),
                )
            )
            if len(selected) == self.max_suggestions:
                break
        return tuple(selected)

    def check(self, text, *, clause_links=(), modifier_links=()):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text) > 10000:
            raise ValueError("Check at most 10,000 characters at a time")
        tokens = tokenize(text)
        clause_links = tuple(clause_links)
        modifier_links = tuple(modifier_links)
        readings = [self.readings(t.form) for t in tokens]
        issues = []
        diagnostics = []
        conditions = {}
        adjective_repairs = {}
        for index, token in enumerate(tokens):
            word = normalize(token.form)
            if not _WORD.fullmatch(word):
                continue
            trusted = any(a.evidence not in _WEAK for a in readings[index])
            flagged_variant = word in self.rejected_forms or (
                bool(readings[index])
                and all(
                    a.evidence == "source_spelling_variant" for a in readings[index]
                )
            )
            if (
                trusted
                or word in self.accepted_forms
                or cardinal_cases(word)
                or (word in self.index.words and not flagged_variant)
            ):
                continue
            radius = min(self.max_distance, 1 if len(word) < 4 else 2)
            candidates = [candidate for candidate, _ in self.index.search(word, radius)]
            suggestions = self.rank(tokens, index, candidates, require_morphology=True)
            # A one-edit repair may bridge an adjective in a numeral phrase.
            # Require every equally close returned proposal to identify the same
            # adjective lemma; do not use a guessed noun/verb as syntax evidence.
            if not readings[index] and suggestions and suggestions[0].distance == 1:
                closest = [s for s in suggestions if s.distance == 1]
                lemmas = []
                for suggestion in closest:
                    values = self.readings(suggestion.replacement)
                    adjectives = {
                        a.lemma
                        for a in values
                        if a.part_of_speech == "adjective" and a.evidence not in _WEAK
                    }
                    if not adjectives or any(
                        a.feature("verb_form") == "finite" for a in values
                    ):
                        break
                    lemmas.append(adjectives)
                if len(lemmas) == len(closest) and len(set.union(*lemmas)) == 1:
                    adjective_repairs[index] = suggestions[0].replacement
            issues.append(
                Issue(
                    "spelling.variant" if flagged_variant else "spelling.unknown",
                    "spelling" if suggestions else "unknown",
                    token.start,
                    token.end,
                    token.form,
                    "No trusted reading was found; these are possible corrections, not proof the word is wrong.",
                    suggestions,
                )
            )
        matches = self.grammar.check(
            tokens,
            readings,
            adjective_repairs=adjective_repairs,
            supplied_links=clause_links,
            supplied_modifiers=modifier_links,
            diagnostics=diagnostics,
        )
        for match in self.grammar.combine(matches, readings):
            token = tokens[match.token_index]
            suggestions = self.rank(tokens, match.token_index, match.replacements)
            if suggestions:
                key = (token.start, token.end, match.rule_id)
                conditions[key] = (*conditions.get(key, ()), *match.conditions)
                issues.append(
                    Issue(
                        match.rule_id,
                        "grammar",
                        token.start,
                        token.end,
                        token.form,
                        match.message,
                        suggestions,
                        match.related_rules,
                    )
                )
        unique = {(issue.start, issue.end, issue.rule_id): issue for issue in issues}
        resolved = resolve_dependencies(
            tuple(sorted(unique.values(), key=lambda i: (i.start, i.end, i.rule_id))),
            conditions,
            tokens,
            self.readings,
            diagnostics,
        )
        return CheckResult(
            text,
            resolved,
            tuple(
                sorted(
                    set(diagnostics), key=lambda d: (d.start, d.end, d.check, d.code)
                )
            ),
        )
