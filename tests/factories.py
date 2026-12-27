"""Small raw-source factories shared by resource and morphology tests."""

import csv
import json
from dataclasses import fields

from ufleba_lens.lexicon.importers import import_kaikki, import_katag
from ufleba_lens.morphology.verbs.fst import VerbRule

NOUN_HEADER = "lemma,stem,alternate_stem,inflection_class\n"
NOUN_REVIEW_HEADER = NOUN_HEADER.rstrip() + ",decision,note,reference\n"


def tagged_form(word, *tags):
    return {"form": word, "tags": list(tags)}


def noun_entry(word, forms=(), senses=None):
    return {
        "word": word,
        "pos": "noun",
        "lang_code": "ka",
        "forms": list(forms),
        "senses": [{}] if senses is None else senses,
    }


def lexical_entry(word, pos, **extra):
    return {"word": word, "pos": pos, "lang_code": "ka", "senses": [{}], **extra}


def prepare_noun_sources(
    tmp_path, entries=None, tagged="წიგნი\tNSN\tწიგნი\n", seed="", reviews=""
):
    raw = tmp_path / "raw"
    source = tmp_path / "kaikki.jsonl"
    source.write_text(
        "".join(
            json.dumps(e, ensure_ascii=False) + "\n"
            for e in (entries or [noun_entry("წიგნი")])
        ),
        encoding="utf-8",
    )
    tagging = tmp_path / "tagging.txt"
    tagging.write_text(tagged, encoding="utf-8")
    import_kaikki(source, raw / "kaikki")
    import_katag(tagging, raw / "katag")
    seed_csv, reviews_csv = tmp_path / "seed.csv", tmp_path / "reviews.csv"
    seed_csv.write_text(NOUN_HEADER + seed, encoding="utf-8")
    reviews_csv.write_text(NOUN_REVIEW_HEADER + reviews, encoding="utf-8")
    return raw, seed_csv, reviews_csv


def prepare_verb_sources(
    tmp_path, entries, tagged="მივიღე\tV:1S:A\tმიიღებს\n", mappings=()
):
    source = tmp_path / "kaikki.jsonl"
    source.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
        encoding="utf-8",
    )
    raw, reviews = tmp_path / "raw", tmp_path / "reviews"
    import_kaikki(source, raw / "kaikki")
    tagged_path = tmp_path / "tagged.txt"
    tagged_path.write_text(tagged, encoding="utf-8")
    import_katag(tagged_path, raw / "katag")
    reviews.mkdir()
    with (reviews / "mappings.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_citation", "lemma", "reference"])
        writer.writerows((*row, "reviewed test fixture") for row in mappings)
    (reviews / "rules.csv").write_text(
        ",".join(f.name for f in fields(VerbRule)) + "\n",
        encoding="utf-8",
    )
    return raw, reviews


def meaning_morphology():
    """Small real FSTs for raw-text integration tests, independent of gold graphs."""
    from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
    from ufleba_lens.morphology.lexical import LexicalFST
    from ufleba_lens.morphology.models import MorphAnalysis
    from ufleba_lens.morphology.nouns.fst import NounEntry, NounFST
    from ufleba_lens.morphology.verbs.fst import VerbFST

    nouns = NounFST(
        [
            NounEntry("გარანტია", "გარანტია", "გარანტი", "vowel_a_truncating"),
            NounEntry("პირობა", "პირობა", "პირობ", "vowel_a_truncating"),
            NounEntry(
                "მომხმარებელი", "მომხმარებელ", "მომხმარებლ", "consonant_syncopating"
            ),
            NounEntry("კანონი", "კანონ", "კანონ", "consonant_stable"),
            NounEntry("უფლება", "უფლება", "უფლებ", "vowel_a_truncating"),
            NounEntry("მუხლი", "მუხლ", "მუხლ", "consonant_stable"),
        ]
    )
    verbs = VerbFST(
        rules=[
            VerbRule("შეზღუდვა", "ზღუდავს", "present", "", "ზღუდავ", "v_s_en"),
            VerbRule("რღვევა", "არღვევს", "present", "", "არღვევ", "v_s_en"),
        ]
    )
    lexical = LexicalFST(
        [
            (
                "რომელი",
                MorphAnalysis.create("რომელი", "pronoun", {"case": "nominative"}),
            ),
            ("არ", MorphAnalysis.create("არ", "particle")),
        ],
        adjectives=["კომერციული", "დადგენილი", "ბათილი", "დამატებითი"],
    )
    return MorphologyAnalyzer(nouns, verbs, lexical)


def modal_morphology():
    """Real FSTs covering the vocabulary of authored modal development cases."""
    from ufleba_lens.morphology.analyzer import MorphologyAnalyzer
    from ufleba_lens.morphology.lexical import LexicalFST
    from ufleba_lens.morphology.models import MorphAnalysis
    from ufleba_lens.morphology.nouns.fst import NounEntry, NounFST
    from ufleba_lens.morphology.verbs.fst import (
        VerbAnalysis,
        VerbFeatures,
        VerbForm,
        VerbFST,
    )

    stable = ["მყიდველი", "გამყიდველი", "მონაცემი", "სუბიექტი", "ნივთი"]
    truncating = ["თანხა", "ანაზღაურება", "თანხმობა", "უფლება"]
    nouns = NounFST(
        [
            *(NounEntry(w, w[:-1], w[:-1], "consonant_stable") for w in stable),
            *(NounEntry(w, w, w[:-1], "vowel_a_truncating") for w in truncating),
            NounEntry("მოვაჭრე", "მოვაჭრე", "მოვაჭრ", "vowel_e_truncating"),
            NounEntry(
                "მომხმარებელი", "მომხმარებელ", "მომხმარებლ", "consonant_syncopating"
            ),
            NounEntry("საქონელი", "საქონელ", "საქონლ", "consonant_syncopating"),
        ]
    )
    verbs = VerbFST(
        [
            VerbForm(
                form,
                VerbAnalysis(
                    lemma,
                    "verbal_noun",
                    form,
                    VerbFeatures(screeve, person, "singular"),
                ),
            )
            for form, lemma, screeve, person in [
                ("აქვს", "ქონა", "present", 3),
                ("მოითხოვოს", "მოთხოვნა", "optative", 3),
                ("მოვითხოვო", "მოთხოვნა", "optative", 1),
                ("გამოიხმოს", "გამოხმობა", "optative", 3),
                ("მიაწოდოს", "მიწოდება", "optative", 3),
                ("მიაწოდა", "მიწოდება", "aorist", 3),
                ("დაიცვას", "დაცვა", "optative", 3),
            ]
        ]
    )
    lexical = LexicalFST(
        [
            ("არ", MorphAnalysis.create("არ", "particle")),
            ("და", MorphAnalysis.create("და", "coordinating_conjunction")),
            (
                "არის",
                MorphAnalysis.create(
                    "ყოფნა",
                    "auxiliary_verb",
                    {"verb_form": "finite", "screeve": "present", "person": 3},
                ),
            ),
        ],
        adjectives=["ვალდებული", "პერსონალური", "მოვაჭრე"],
    )
    return MorphologyAnalyzer(nouns, verbs, lexical)
