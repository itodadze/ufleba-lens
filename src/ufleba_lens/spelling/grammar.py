"""Conservative grammar constraints over FST readings and optional known links."""

from collections import defaultdict
from dataclasses import dataclass, replace

from ufleba_lens.spelling.numerals import counted_nouns
from ufleba_lens.spelling.object_cases import infer_object_links
from ufleba_lens.spelling.rules import (
    CASES,
    CLAUSE_BOUNDARIES,
    PERSONAL_HOSTS,
    POSTPOSITIONS,
    SUBJECT_IDS,
    SUBJECTS,
)
from ufleba_lens.text import normalize, quoted_token_indices

_HEADS = {"noun", "proper_noun", "pronoun", "numeral"}
_WEAK = {"source_form_of", "source_spelling_variant"}


@dataclass(frozen=True)
class Match:
    token_index: int
    rule_id: str
    message: str
    replacements: tuple[str, ...]
    required_features: tuple[tuple[str, str], ...] = ()
    related_rules: tuple[str, ...] = ()


def _cases(readings):
    if not readings or any(a.feature("case") is None for a in readings):
        return set()
    return {a.feature("case") for a in readings}


def _check_index(index, tokens):
    if type(index) is not int or not 0 <= index < len(tokens):
        raise ValueError("Syntax links must identify existing zero-based tokens")


def _plain(reading):
    return (
        reading.evidence not in _WEAK
        and not reading.feature("postposition")
        and not reading.feature("copula_person")
        and not reading.feature("clitic")
        and not any(
            m.kind == "clitic" for d in reading.decompositions for m in d.morphemes
        )
    )


class GrammarChecker:
    def __init__(self, morphology):
        self.morphology = morphology

    def _verb_readings(self, word):
        values = tuple(
            a for a in self.morphology.verbs.analyze(word) if a.evidence not in _WEAK
        )
        # A duplicate imperative with unspecified screeve adds no case ambiguity
        # when the very same analysis is also explicitly attested in series II.
        anchored_imperatives = {
            replace(
                a,
                features=replace(a.features, screeve="unspecified", mood="imperative"),
            )
            for a in values
            if a.features.screeve in {"aorist", "optative"}
        }
        return tuple(a for a in values if a not in anchored_imperatives)

    def _verb_forms(self, readings, person, number):
        forms = set()
        for a in readings:
            f = a.features
            if f.screeve == "unspecified":
                continue
            forms.update(
                self.morphology.verbs.generate(
                    a.lemma,
                    screeve=f.screeve,
                    person=person,
                    number=number,
                    object_person=f.object_person,
                    object_number=f.object_number,
                    source_citation=a.source_citation,
                )
            )
        return tuple(sorted(forms))

    def _nominal_forms(self, readings, cases, *, modifier=False):
        words = set()
        for a in readings:
            if not _plain(a):
                continue
            number = "singular" if modifier else a.feature("number")
            if number is None:
                continue
            for case in cases:
                features = {"case": case, "number": number}
                if modifier:
                    features["usage"] = "attributive"
                words.update(
                    self.morphology.generate(a.lemma, a.part_of_speech, **features)
                )
        return tuple(sorted(words))

    def combine(self, matches, readings):
        """One proposal per token, satisfying all applicable nominal constraints."""
        groups = defaultdict(list)
        for match in matches:
            groups[match.token_index].append(match)
        for index, group in groups.items():
            if len(group) == 1 or not all(m.required_features for m in group):
                yield from group
                continue
            constraints = {}
            for match in group:
                for key, value in match.required_features:
                    if key in constraints and constraints[key] != value:
                        raise ValueError(
                            f"Conflicting grammar constraints for token {index}: {key}."
                        )
                    constraints[key] = value
            forms = set()
            pos = (
                {"adjective"}
                if any(m.rule_id.startswith("modifier.") for m in group)
                else _HEADS
            )
            for a in readings[index]:
                if a.part_of_speech not in pos or not _plain(a):
                    continue
                features = {k: a.feature(k) for k in ("case", "number")}
                features.update(constraints)
                if all(v is not None for v in features.values()):
                    forms.update(
                        self.morphology.generate(a.lemma, a.part_of_speech, **features)
                    )
            if forms:
                yield replace(
                    group[0],
                    replacements=tuple(sorted(forms)),
                    message=" ".join(dict.fromkeys(m.message for m in group)),
                    required_features=tuple(sorted(constraints.items())),
                    related_rules=tuple(dict.fromkeys(m.rule_id for m in group[1:])),
                )

    def automatic(self, tokens, readings, *, adjective_repairs=None, supplied_links=()):
        words = [normalize(t.form) for t in tokens]
        quoted = quoted_token_indices(tokens)
        matches = []
        inferred = tuple(
            infer_object_links(
                tokens, readings, self._verb_readings, supplied_links=supplied_links
            )
        )
        for match in self.linked(tokens, readings, inferred):
            matches.append(
                replace(
                    match,
                    rule_id="goods_object.aorist_optative",
                    message="With this purchase/delivery verb and first/second-person subject, the goods object takes nominative case.",
                )
            )
        for index, heads, notes in counted_nouns(
            tokens,
            readings,
            adjective_repairs or {},
            case_overrides={link.direct_object: "nominative" for link in inferred},
        ):
            forms = set()
            for head in heads:
                forms.update(
                    self.morphology.generate(
                        head.lemma, "noun", case=head.feature("case"), number="singular"
                    )
                )
            if forms:
                message = "After a cardinal numeral, use a singular counted noun."
                if notes:
                    message += (
                        " Assuming the adjective correction: "
                        + "; ".join(
                            f"{original} → {replacement}"
                            for original, replacement in notes
                        )
                        + "."
                    )
                matches.append(
                    Match(
                        index,
                        "numeral.noun_number",
                        message,
                        tuple(sorted(forms)),
                        (("number", "singular"),),
                    )
                )
        for i, marker in enumerate(words):
            if marker not in POSTPOSITIONS or i == 0 or i in quoted or i - 1 in quoted:
                continue
            # Despite can precede its nominal: ... მიუხედავად წვიმისა ... .
            # Do not reinterpret the preceding word as its postpositional host.
            if (
                marker == "მიუხედავად"
                and i + 1 < len(words)
                and any(
                    a.part_of_speech in _HEADS | {"adjective", "determiner"}
                    for a in readings[i + 1]
                )
            ):
                continue
            host = words[i - 1]
            if host in PERSONAL_HOSTS:
                replacement, identifier = PERSONAL_HOSTS[host]
                matches.append(
                    Match(
                        i - 1,
                        "personal_postposition." + identifier,
                        "This I/II-person pronominal host omits -ს before the postposition.",
                        (replacement,),
                    )
                )
                continue
            # Personal pronouns have their own case/allomorph behavior.
            if host in {*SUBJECTS, "ჩემ"}:
                continue
            heads = [
                a
                for a in readings[i - 1]
                if a.part_of_speech in _HEADS
                and not a.feature("postposition")
                and not a.feature("copula_person")
            ]
            possible = _cases(heads)
            expected = POSTPOSITIONS[marker]
            if possible and expected not in possible:
                forms = self._nominal_forms(heads, {expected})
                if forms:
                    matches.append(
                        Match(
                            i - 1,
                            "postposition." + marker,
                            f"{marker} requires a {expected} nominal host.",
                            forms,
                            (("case", expected),),
                        )
                    )

        # Hard clause boundaries and coordination block cross-clause agreement.
        begin = 0
        for end in range(len(tokens) + 1):
            if end != len(tokens) and words[end] not in CLAUSE_BOUNDARIES:
                continue
            scope = range(begin, end)
            begin = end + 1
            if any(i in quoted for i in scope):
                continue
            pronouns = [
                i
                for i in scope
                if words[i] in SUBJECTS
                and not (i + 1 < end and words[i + 1] in POSTPOSITIONS)
            ]
            verbs = [
                (i, self._verb_readings(words[i]))
                for i in scope
                if any(a.feature("verb_form") == "finite" for a in readings[i])
                and words[i] != "უნდა"
            ]
            verbs = [(i, values) for i, values in verbs if values]
            # Another personal/demonstrative subject or an animate NP can make
            # an I/II-person pronoun an object. Do not guess its syntactic role.
            competing = [
                i
                for i in scope
                if i not in pronouns
                and any(
                    a.part_of_speech == "pronoun"
                    or a.part_of_speech in _HEADS
                    and a.lemma
                    in {
                        "მომხმარებელი",
                        "მოვაჭრე",
                        "მყიდველი",
                        "გამყიდველი",
                        "კურიერი",
                        "ოპერატორი",
                    }
                    for a in readings[i]
                )
            ]
            if len(pronouns) != 1 or len(verbs) != 1 or competing:
                continue
            index, finite = verbs[0]
            person, number = SUBJECTS[words[pronouns[0]]]
            if any(
                a.features.person is None or a.features.number is None for a in finite
            ):
                continue
            if any(
                (a.features.person, a.features.number) == (person, number)
                for a in finite
            ):
                continue
            if any(
                a.features.object_person == person
                and a.features.object_number in {None, number}
                for a in finite
            ):
                continue
            forms = self._verb_forms(finite, person, number)
            if forms:
                matches.append(
                    Match(
                        index,
                        "subject." + SUBJECT_IDS[words[pronouns[0]]],
                        f"With explicit {tokens[pronouns[0]].form}, the verb needs subject person {person}, {number}. Object agreement is kept separate.",
                        forms,
                    )
                )
        return tuple(matches)

    def linked(self, tokens, readings, clause_links=(), modifier_links=()):
        matches = []
        for link in clause_links:
            _check_index(link.predicate, tokens)
            if link.verb_class != "class_1_transitive":
                raise ValueError(
                    "Only an explicitly declared class-1 transitive frame is supported"
                )
            indices = [
                link.predicate,
                *(i for i in (link.subject, link.direct_object) if i is not None),
            ]
            for index in indices:
                _check_index(index, tokens)
            if len(set(indices)) != len(indices):
                raise ValueError(
                    "A syntax link cannot reuse one token for distinct core roles"
                )
            finite = self._verb_readings(normalize(tokens[link.predicate].form))
            if not finite or any(
                a.features.inverted
                or a.features.screeve not in {"present", "future", "aorist", "optative"}
                for a in finite
            ):
                continue
            series = {
                "present_future"
                if a.features.screeve in {"present", "future"}
                else "aorist_optative"
                for a in finite
            }
            if len(series) != 1:
                continue
            series = series.pop()
            frame = (
                {"subject": "nominative", "object": "dative"}
                if series == "present_future"
                else {"subject": "ergative", "object": "nominative"}
            )
            for role, index in (
                ("subject", link.subject),
                ("object", link.direct_object),
            ):
                if index is None:
                    continue
                heads = [
                    a
                    for a in readings[index]
                    if a.part_of_speech in _HEADS
                    and not a.feature("postposition")
                    and not a.feature("copula_person")
                ]
                cases = _cases(heads)
                if cases and frame[role] not in cases:
                    forms = self._nominal_forms(heads, {frame[role]})
                    if forms:
                        matches.append(
                            Match(
                                index,
                                f"class1.{role}.{series}",
                                f"The supplied class-1 {role} link requires {frame[role]} in {series}.",
                                forms,
                                (("case", frame[role]),),
                            )
                        )
        for link in modifier_links:
            _check_index(link.modifier, tokens)
            _check_index(link.head, tokens)
            if link.modifier == link.head:
                raise ValueError("A modifier cannot be its own head")
            heads = [a for a in readings[link.head] if a.part_of_speech in _HEADS]
            modifiers = [
                a for a in readings[link.modifier] if a.part_of_speech == "adjective"
            ]
            # A declared attributive link licenses the complete FST attributive
            # paradigm; an untagged dictionary citation is not an extra case.
            attributive = [a for a in modifiers if a.feature("usage") == "attributive"]
            if attributive:
                modifiers = attributive
            expected, actual = _cases(heads), _cases(modifiers)
            if (
                not expected
                or not actual
                or expected & actual
                or not expected <= set(CASES)
                or len(expected) != 1
            ):
                continue
            forms = self._nominal_forms(modifiers, expected, modifier=True)
            if forms:
                for case in sorted(expected):
                    matches.append(
                        Match(
                            link.modifier,
                            "modifier." + case,
                            f"The supplied modifier–head link requires {case}; modifier number is not copied from the head.",
                            forms,
                            (
                                ("case", case),
                                ("number", "singular"),
                                ("usage", "attributive"),
                            ),
                        )
                    )
        return tuple(matches)
