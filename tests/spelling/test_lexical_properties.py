"""Grammatical properties parameterize algorithms; examples never supply answers."""

import json
from dataclasses import replace

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.lexicon.grammar import (
    LEXICON_PATH,
    Adposition,
    VerbFrame,
    default_lexicon,
    load_lexicon,
    validate_inventory,
)
from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
from ufleba_lens.morphology.models import MorphAnalysis
from ufleba_lens.morphology.verbs.fst import (
    VerbAnalysis,
    VerbFeatures,
    VerbForm,
    VerbFST,
)
from ufleba_lens.spelling.catalog import _example
from ufleba_lens.spelling.checker import SpellChecker
from ufleba_lens.spelling.frames import resolve_frame
from ufleba_lens.spelling.grammar_rules.context import RuleContext
from ufleba_lens.spelling.grammar_rules.postpositions import check_postpositions
from ufleba_lens.spelling.grammar_rules.subject_agreement import (
    check_subject_number_agreement,
)
from ufleba_lens.spelling.syntax_links import infer_clause_links
from ufleba_lens.text import tokenize


def context(checker, text, **kwargs):
    tokens = tokenize(text)
    return RuleContext(
        checker.morphology, tokens, [checker.readings(t.form) for t in tokens], **kwargs
    )


@pytest.mark.parametrize(
    "change", ["case", "position", "person", "duplicate", "valency", "class"]
)
def test_invalid_lexical_properties_are_rejected(tmp_path, change):
    book = json.loads((PROJECT_ROOT / LEXICON_PATH).read_text())
    if change == "case":
        book["adpositions"][0]["case"] = "invented"
    elif change == "position":
        book["adpositions"][0]["positions"] = ["anywhere"]
    elif change == "person":
        book["personal_pronouns"][0]["person"] = True
    elif change == "duplicate":
        book["verb_frames"].append(book["verb_frames"][0])
    elif change == "valency":
        book["verb_frames"][0]["indirect_object"] = "unknown"
    else:
        book["verb_frames"][0]["verb_class"] = "guessed"
    path = tmp_path / "grammar.json"
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError):
        load_lexicon(path)


@pytest.mark.parametrize(
    "text,original,replacement",
    [
        ("მიუხედავად ექიმს.", "ექიმს", "ექიმის"),
        ("ექიმს მიუხედავად.", "ექიმს", "ექიმის"),
        ("მე მიერ.", "მე", "ჩემ"),
        ("ჩემს მიერ.", "ჩემს", "ჩემ"),
    ],
)
def test_attachment_uses_position_and_pronoun_properties(
    checker, text, original, replacement
):
    (issue,) = [i for i in checker.check(text).issues if i.kind == "grammar"]
    assert issue.original == original and replacement in {
        s.replacement for s in issue.suggestions
    }


@pytest.mark.parametrize(
    "text",
    [
        "ექიმის მიუხედავად.",
        "მიუხედავად ექიმის.",
        "მე მიუხედავად ექიმის.",
        "წერილი მიუხედავად ექიმის.",
        "ჩემ მიერ.",
    ],
)
def test_valid_or_competing_adposition_attachments_are_preserved(checker, text):
    assert not [i for i in checker.check(text).issues if i.kind == "grammar"]


def test_a_new_adposition_entry_uses_the_same_attachment_algorithm(checker):
    properties = replace(
        default_lexicon(),
        adpositions=(
            *default_lexicon().adpositions,
            Adposition("გარდა", "genitive", ("after",)),
        ),
    )
    ctx = context(checker, "ექიმს გარდა.", lexicon=properties)
    (match,) = check_postpositions(ctx)
    assert match.rule_id == "postposition.გარდა" and "ექიმის" in match.replacements


def test_animate_plural_rule_requires_explicit_lexical_evidence(checker):
    ctx = context(checker, "მოვაჭრეებმა ნივთი დააბრუნა")
    links = tuple(infer_clause_links(ctx))
    assert links and not check_subject_number_agreement(ctx, links)
    ctx.readings[0] = tuple(
        replace(
            a,
            features=tuple(sorted({**dict(a.features), "animacy": "animate"}.items())),
        )
        for a in ctx.readings[0]
    )
    (match,) = check_subject_number_agreement(ctx, links)
    assert (
        match.rule_id == "subject.animate_plural" and "დააბრუნეს" in match.replacements
    )


def test_unclassified_finite_word_is_not_excluded_by_its_spelling(checker):
    # Simulate lexical "wants" and an additional finite clause predicate.
    ctx = context(checker, "ჩვენ უნდა მივიღე ნივთი")
    ctx.readings[1] = (MorphAnalysis.create("ნდომა", "verb", {"verb_form": "finite"}),)
    original = ctx.verb_readings
    ctx.verb_readings = lambda word: (
        (
            VerbAnalysis(
                "ნდომა",
                "verbal_noun",
                "უნდა",
                VerbFeatures("present", 3, "singular", inverted=True),
            ),
        )
        if word == "უნდა"
        else original(word)
    )
    assert len(ctx.predicates(range(4))) == 2
    from ufleba_lens.spelling.grammar_rules.subject_agreement import (
        check_subject_agreement,
    )

    assert not check_subject_agreement(ctx)


def test_unknown_catalog_entry_fails_instead_of_showing_an_unrelated_example():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="Missing display example"):
        _example(SimpleNamespace(id="new.unregistered"))


def test_display_examples_are_never_consulted_for_actual_corrections(
    checker, monkeypatch
):
    def forbidden(*args):
        raise AssertionError("Display examples must not supply correction answers")

    monkeypatch.setattr("ufleba_lens.spelling.catalog._example", forbidden)
    (issue,) = [
        i for i in checker.check("ჩვენ მივიღე ნივთი.").issues if i.kind == "grammar"
    ]
    assert issue.suggestions[0].replacement == "მივიღეთ"


def test_new_verb_class_entry_works_without_changing_the_algorithm(checker):
    verbs = VerbFST(
        [
            VerbForm(
                "დახატა",
                VerbAnalysis(
                    "ხატვა",
                    "verbal_noun",
                    "ხატავს",
                    VerbFeatures("aorist", 3, "singular"),
                ),
            )
        ],
        [],
    )
    morphology = MorphologyAnalyzer(
        checker.morphology.nouns, verbs, checker.morphology.lexical
    )
    unknown = SpellChecker(morphology, checker.index, checker.language_model)
    text = "სტუდენტმა ქვას დახატა."
    assert not [i for i in unknown.check(text).issues if i.kind == "grammar"]
    properties = replace(
        default_lexicon(),
        verb_frames=(
            *default_lexicon().verb_frames,
            VerbFrame("ხატვა", "ხატავს", "class_1_transitive", False),
        ),
    )
    known = SpellChecker(
        morphology, checker.index, checker.language_model, grammar_lexicon=properties
    )
    (issue,) = [i for i in known.check(text).issues if i.kind == "grammar"]
    assert issue.original == "ქვას" and issue.suggestions[0].replacement == "ქვა"


@pytest.mark.parametrize(
    "change",
    [
        "class_evidence",
        "valency_evidence",
        "method",
        "location",
        "absolute",
        "parent",
        "http",
        "empty_host",
    ],
)
def test_frame_evidence_is_required_and_validated(tmp_path, change):
    book = json.loads((PROJECT_ROOT / LEXICON_PATH).read_text())
    frame = book["verb_frames"][0]
    if change in {"class_evidence", "valency_evidence"}:
        property_name = (
            "verb_class" if change == "class_evidence" else "indirect_object"
        )
        frame["evidence"] = [
            e for e in frame["evidence"] if e["supports"] != property_name
        ]
    elif change == "method":
        frame["evidence"][0]["method"] = "guessed"
    elif change == "location":
        frame["evidence"][0]["location"] = ""
    else:
        frame["evidence"][0]["source"] = {
            "absolute": "/tmp/reference.csv",
            "parent": "../reference.csv",
            "http": "http://example.org/grammar",
            "empty_host": "https:///grammar",
        }[change]
    path = tmp_path / "grammar.json"
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError):
        load_lexicon(path)


def test_unknown_valency_is_distinct_from_a_reviewed_two_argument_frame(checker):
    reading = checker.morphology.verbs.analyze("მიიღო")[0]
    book = default_lexicon()
    frames = tuple(replace(f, indirect_object=None) for f in book.verb_frames)
    uncertain = replace(book, verb_frames=frames)
    reasons = []
    assert (
        resolve_frame([reading], uncertain, report=lambda *r: reasons.append(r)) is None
    )
    assert reasons[0][0] == "uncertain_valency"
    # Class evidence still licenses subject agreement independent of valency.
    assert (
        resolve_frame([reading], uncertain, require_valency=False).subject == "ergative"
    )
    assert resolve_frame([reading], book).indirect_object is False


def test_indirect_object_morphology_can_establish_recipient_valency(checker):
    reading = checker.morphology.verbs.analyze("მიიღო")[0]
    reading = replace(
        reading, features=replace(reading.features, object_role="indirect_object")
    )
    book = default_lexicon()
    book = replace(
        book,
        verb_frames=tuple(replace(f, indirect_object=None) for f in book.verb_frames),
    )
    assert resolve_frame([reading], book).indirect_object is True


def test_inventory_checks_lexeme_identity_including_the_citation(checker):
    book = default_lexicon()
    present = replace(
        book, verb_frames=tuple(f for f in book.verb_frames if f.lemma == "მიღება")
    )
    assert (
        validate_inventory(present, checker.morphology.verbs)["attested_lexemes"] == 1
    )
    wrong_voice = replace(present.verb_frames[0], source_citation="მიიღება")
    with pytest.raises(ValueError, match="no matching morphology lexeme"):
        validate_inventory(
            replace(present, verb_frames=(wrong_voice,)), checker.morphology.verbs
        )


def test_project_evidence_does_not_claim_independent_expert_verification():
    frames = default_lexicon().verb_frames
    assert len(frames) == 16
    assert any(f.indirect_object is None for f in frames)
    assert all(e.method == "project_review" for f in frames for e in f.evidence)
