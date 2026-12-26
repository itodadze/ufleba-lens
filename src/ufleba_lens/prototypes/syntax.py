"""Phase 1 case-based role assignment for one supplied Georgian clause.

The supported class is explicitly declared class_1_transitive, not every verb
that is semantically transitive. Its present/future frame expects a nominative
subject and dative direct object; its aorist/optative (II კავშირებითი) frame
expects an ergative subject and nominative direct object. This models the case
shift seen in C04/C06/C08 and the two clauses of L06. Ergative is therefore not
treated as a synonym for past tense.

Callers supply the class, screeve, and separate core noun phrases from just one
clause. Each phrase has a noun/proper-noun head with an upstream case analysis;
modifiers stay inside their phrase, and postpositional phrases are excluded.
Pronouns, omitted arguments, coordination, case alternatives, and other verb
classes are outside this prototype. Phrase detection and morphology come later.

All role assignments licensed by the frame are retained without using word
order, suffix guesses, sentence IDs, or lexical lookups. Dative recipients can
compete with direct objects; this module cannot disambiguate them by case alone.
Missing roles produce partial assignments. Unspecified case blocks resolution.
Resolved means a unique assignment within the supplied input, not a judgment
that the entire sentence is grammatical. Negation and other semantics are not
interpreted: assigning an actor does not assert that an action actually occurred.

For the free-word-order prototype, analyze_ordered_clause accepts noun phrases
and one predicate in their supplied surface order. It reuses the case-frame
analyzer and produces phrase-level dependencies with the predicate as root.
Stable occurrence IDs identify the same units across controlled reorderings;
candidate graphs are ordered by those IDs, never by surface position. Noun
phrases stay intact. This demonstrates role invariance, not identical emphasis
or the acceptability of every permutation in every discourse context.

Rule reference (syntactic patterns across series):
https://georgian.se/kartuli/GeoGrammar/05Verb/Conjugation/ConjGen/01Screeves.html
Word order and information structure:
https://pub.sfb632.uni-potsdam.de/downloads/publications/D2_Skopeteas_2007_2.pdf
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import product
from typing import Literal

from ufleba_lens.prototypes.disambiguation import WordAnalysis


@dataclass(frozen=True)
class NounPhrase:
    """One phrase occurrence; IDs are unique within the supplied clause."""

    id: int
    text: str
    head: WordAnalysis

    def __post_init__(self) -> None:
        if type(self.id) is not int or self.id < 1:
            raise ValueError("phrase id must be a positive integer")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("phrase text must be a nonblank string")
        if not isinstance(self.head, WordAnalysis):
            raise TypeError("phrase head must be WordAnalysis")


@dataclass(frozen=True)
class Predicate:
    """One predicate unit with supplied verb class/screeve and a stable ID."""

    id: int
    text: str
    verb_class: str
    screeve: str

    def __post_init__(self) -> None:
        if type(self.id) is not int or self.id < 1:
            raise ValueError("predicate id must be a positive integer")
        for name in ("text", "verb_class", "screeve"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"predicate {name} must be a nonblank string")


@dataclass(frozen=True)
class RoleAssignment:
    """One possible subject/object pairing; None denotes a missing role."""

    subject: NounPhrase | None
    direct_object: NounPhrase | None


@dataclass(frozen=True)
class Dependency:
    """A phrase-level grammatical relation between stable occurrence IDs."""

    head_id: int
    dependent_id: int
    relation: Literal["subject", "direct_object"]


@dataclass(frozen=True)
class ClauseResult:
    """Assignments and explanations, conditional on the supplied analyses."""

    status: Literal["resolved", "ambiguous", "incomplete", "unknown"]
    candidates: tuple[RoleAssignment, ...]
    explanations: tuple[str, ...]
    predicate: Predicate | None = None

    @property
    def dependencies(self) -> tuple[tuple[Dependency, ...], ...]:
        """One graph per role candidate; no graphs without a supplied predicate.

        The predicate is the root. Partial assignments contain only known links.
        Graphs retain ambiguity rather than merging incompatible readings.
        """
        if self.predicate is None:
            return ()
        return tuple(
            tuple(
                Dependency(self.predicate.id, phrase.id, relation)
                for relation, phrase in (
                    ("subject", candidate.subject),
                    ("direct_object", candidate.direct_object),
                )
                if phrase is not None
            )
            for candidate in self.candidates
        )


# ბრუნვითი ჩარჩოები: (ქვემდებარე, პირდაპირი ობიექტი).
_CASE_FRAMES = {
    "present": ("nominative", "dative"),  # აწმყო
    "future": ("nominative", "dative"),  # მყოფადი
    "aorist": ("ergative", "nominative"),  # წყვეტილი
    "optative": ("ergative", "nominative"),  # II კავშირებითი
}


def analyze_clause(
    noun_phrases: Iterable[NounPhrase],
    *,
    verb_class: str,
    screeve: str,
) -> ClauseResult:
    """Assign roles using known cases and a supported class/screeve frame.

    Unknown class/screeve or non-nominal heads return unknown. Missing cases or
    roles return incomplete; multiple complete pairings return ambiguous. Phrase
    IDs identify occurrences, so repeated text is never silently deduplicated.
    """
    if not isinstance(verb_class, str) or not isinstance(screeve, str):
        raise TypeError("verb_class and screeve must be strings")
    phrases = tuple(noun_phrases)
    if any(not isinstance(phrase, NounPhrase) for phrase in phrases):
        raise TypeError("noun_phrases must contain NounPhrase values")
    if len({phrase.id for phrase in phrases}) != len(phrases):
        raise ValueError("phrase IDs must be unique within a clause")

    frame = _CASE_FRAMES.get(screeve)
    if verb_class != "class_1_transitive" or frame is None:
        return ClauseResult("unknown", (), ("unsupported_class_or_screeve",))
    if any(
        phrase.head.part_of_speech not in {"noun", "proper_noun"} for phrase in phrases
    ):
        return ClauseResult(
            "unknown",
            (),
            ("unsupported_head: only noun/proper-noun heads are supported.",),
        )

    subject_case, object_case = frame
    explanations = [
        (
            f"class_1_{screeve}: subject requires {subject_case}; "
            f"direct object requires {object_case}."
        )
    ]
    if any(phrase.head.case is None for phrase in phrases):
        return ClauseResult(
            "incomplete",
            (),
            (*explanations, "missing_case: every supplied head needs a known case."),
        )

    subjects = tuple(phrase for phrase in phrases if phrase.head.case == subject_case)
    objects = tuple(phrase for phrase in phrases if phrase.head.case == object_case)
    assignments = tuple(
        RoleAssignment(subject, direct_object)
        for subject, direct_object in product(subjects or (None,), objects or (None,))
    )
    if not subjects or not objects:
        if not subjects:
            explanations.append(
                f"missing_subject: no {subject_case} noun phrase supplied."
            )
        if not objects:
            explanations.append(
                f"missing_direct_object: no {object_case} noun phrase supplied."
            )
        status = "incomplete"
    elif len(assignments) > 1:
        status = "ambiguous"
        explanations.append(
            "competing_phrases: case alone licenses multiple subject/object pairings."
        )
    else:
        status = "resolved"
    return ClauseResult(status, assignments, tuple(explanations))


def analyze_ordered_clause(
    constituents: Iterable[NounPhrase | Predicate],
) -> ClauseResult:
    """Analyze pre-segmented clause units in any supplied surface order.

    Exactly one predicate is supported. Missing predicates return incomplete;
    multiple predicates return unknown because clause splitting is not inferred.
    Class/screeve come from the supplied predicate, not from its spelling.
    """
    units = tuple(constituents)
    if any(not isinstance(unit, (NounPhrase, Predicate)) for unit in units):
        raise TypeError("constituents must contain NounPhrase or Predicate values")
    if len({unit.id for unit in units}) != len(units):
        raise ValueError("constituent IDs must be unique within a clause")
    predicates = tuple(unit for unit in units if isinstance(unit, Predicate))
    if not predicates:
        return ClauseResult(
            "incomplete",
            (),
            ("missing_predicate: supply one analyzed predicate unit.",),
        )
    if len(predicates) > 1:
        return ClauseResult(
            "unknown", (), ("multiple_predicates: supply a single clause/predicate.",)
        )

    predicate = predicates[0]
    # Stable IDs make alternative ordering reproducible; all licensed readings
    # are still returned. No first-phrase or nearest-to-verb tie-break is used.
    phrases = sorted(
        (unit for unit in units if isinstance(unit, NounPhrase)),
        key=lambda phrase: phrase.id,
    )
    result = analyze_clause(
        phrases, verb_class=predicate.verb_class, screeve=predicate.screeve
    )
    return replace(
        result,
        predicate=predicate,
        explanations=(
            *result.explanations,
            (
                "constituent_order: roles follow the case frame; surface position "
                "does not select a subject or object."
            ),
        ),
    )
