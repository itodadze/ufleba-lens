"""Exercise bounded verb analysis independently and against the corpus examples."""

from pathlib import Path

import pytest

from ufleba_lens.corpus import load_corpus
from ufleba_lens.disambiguation import WordAnalysis
from ufleba_lens.morphology import Agreement, analyze_verb, segment_word


def test_plural_suffix_does_not_uniquely_identify_the_plural_participant():
    result = analyze_verb("გამოგიგზავნით")
    assert result.status == "ambiguous"
    assert {
        (candidate.subject, candidate.indirect_object)
        for candidate in result.candidates
    } == {
        (Agreement(1, "singular"), Agreement(2, "plural")),
        (Agreement(1, "plural"), Agreement(2, "singular")),
        (Agreement(1, "plural"), Agreement(2, "plural")),
    }
    assert all(candidate.lemma == "გამოგზავნა" for candidate in result.candidates)


def test_singular_sender_selects_plural_or_polite_recipient():
    result = analyze_verb("გამოგიგზავნით", subject=Agreement(1, "singular"))
    assert result.status == "resolved"
    assert result.candidates[0].indirect_object == Agreement(2, "plural")


def test_explicit_we_does_not_determine_recipient_number():
    result = analyze_verb("გამოგიგზავნით", subject=Agreement(1, "plural"))
    assert result.status == "ambiguous"
    assert {candidate.indirect_object.number for candidate in result.candidates} == {
        "singular",
        "plural",
    }


def test_polite_recipient_does_not_determine_sender_number():
    result = analyze_verb("გამოგიგზავნით", indirect_object=Agreement(2, "plural"))
    assert result.status == "ambiguous"
    assert {candidate.subject.number for candidate in result.candidates} == {
        "singular",
        "plural",
    }


def test_explicit_subject_and_recipient_resolve_institutional_we_reading():
    result = analyze_verb(
        "გამოგიგზავნით",
        subject=Agreement(1, "plural"),
        indirect_object=Agreement(2, "plural"),
    )
    assert result.status == "resolved"
    candidate = result.candidates[0]
    assert candidate.subject == Agreement(1, "plural")
    assert candidate.indirect_object == Agreement(2, "plural")


@pytest.mark.parametrize(
    ("form", "screeve"),
    [
        ("გამოგიგზავნით", "future"),
        ("გამოგიგზავნეთ", "aorist"),
        # These singular-recipient forms are not present in the collected corpus.
        ("გამოგიგზავნი", "future"),
        ("გამოგიგზავნე", "aorist"),
    ],
)
def test_sending_pattern_recognizes_screeves_beyond_collected_surface_forms(
    form, screeve
):
    result = analyze_verb(form)
    assert result.status in {"resolved", "ambiguous"}
    assert all(candidate.screeve == screeve for candidate in result.candidates)
    assert all(candidate.rule == f"send_{screeve}" for candidate in result.candidates)
    if not form.endswith("თ"):
        assert result.status == "resolved"
        assert result.candidates[0].subject == Agreement(1, "singular")
        assert result.candidates[0].indirect_object == Agreement(2, "singular")


def test_first_person_marker_has_different_roles_in_perfect_and_charge_patterns():
    received = analyze_verb("მიმიღია")
    charged = analyze_verb("ჩამომეჭრა")
    assert received.status == charged.status == "resolved"
    perfect = received.candidates[0]
    charge = charged.candidates[0]
    assert (perfect.lemma, perfect.screeve) == ("მიღება", "first_perfect")
    assert perfect.subject == Agreement(1, "singular")
    assert perfect.indirect_object is None
    assert perfect.rule == "receive_first_perfect_inversion"
    assert (charge.lemma, charge.screeve) == ("ჩამოჭრა", "aorist")
    assert charge.subject == Agreement(3, "singular")
    assert charge.indirect_object == Agreement(1, "singular")
    assert charge.rule == "charge_aorist_affected_object"


@pytest.mark.parametrize(
    "form", ["", "უცნობია", "გამოგიგზავნით.", "არგამოგიგზავნით", "გამოგიგზავნოთ"]
)
def test_unsupported_words_and_partial_matches_are_unknown(form):
    result = analyze_verb(form, subject=Agreement(1, "singular"))
    assert result.status == "unknown"
    assert result.candidates == ()


@pytest.mark.parametrize(
    "hints",
    [
        {"subject": Agreement(3, "singular")},
        {"indirect_object": Agreement(1, "singular")},
        {
            "subject": Agreement(1, "singular"),
            "indirect_object": Agreement(2, "singular"),
        },
    ],
)
def test_incompatible_hints_are_conflicts_rather_than_unknown_words(hints):
    result = analyze_verb("გამოგიგზავნით", **hints)
    assert result.status == "conflict"
    assert result.candidates == ()
    # A constrained call does not modify the available readings for later calls.
    assert len(analyze_verb("გამოგიგზავნით").candidates) == 3


@pytest.mark.parametrize("person", [True, "1", 0, 4])
def test_agreement_rejects_invalid_person_values(person):
    with pytest.raises(ValueError, match="person"):
        Agreement(person, "singular")


def test_agreement_rejects_abbreviated_number():
    with pytest.raises(ValueError, match="number"):
        Agreement(1, "Sing")


@pytest.mark.parametrize(
    "arguments",
    [{"form": None}, {"subject": "ჩვენ"}, {"indirect_object": {"person": 2}}],
)
def test_analyzer_requires_typed_inputs(arguments):
    with pytest.raises(TypeError):
        analyze_verb(**({"form": "გამოგიგზავნით"} | arguments))


def test_supported_corpus_readings_are_derived_without_using_annotation_labels():
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    checked = []
    for sentence in corpus["sentences"]:
        for token in sentence["tokens"]:
            for component in token["components"]:
                expected = component["features"]
                if "screeve" not in expected:
                    continue
                # Only the surface word is passed to the analyzer. Labels are
                # reference answers, never input features or sentence-ID lookups.
                result = analyze_verb(component["form"])
                assert any(
                    candidate.lemma == component["lemma"]
                    and candidate.screeve == expected["screeve"]
                    and candidate.subject
                    == Agreement(expected["person"], expected["number"])
                    and candidate.indirect_object
                    == (
                        Agreement(
                            expected["indirect_object_person"],
                            expected["indirect_object_number"],
                        )
                        if "indirect_object_person" in expected
                        else None
                    )
                    for candidate in result.candidates
                ), (sentence["id"], component["form"])
                checked.append((sentence["id"], component["form"]))
    assert set(checked) == {
        ("C03", "გამოგიგზავნით"),
        ("C11", "გამოგიგზავნეთ"),
        ("C12", "გამოგიგზავნით"),
        ("C16", "მიმიღია"),
        ("C20", "გამოგიგზავნეთ"),
        ("C24", "გამოგიგზავნით"),
        ("C28", "გამოგიგზავნეთ"),
        ("C29", "გამოგიგზავნით"),
        ("C31", "ჩამომეჭრა"),
        ("C33", "გამოგიგზავნით"),
    }


@pytest.mark.parametrize(
    ("form", "components", "lemmas"),
    [
        ("ბათილია", ("ბათილი", "ა"), ("ბათილი", "ყოფნა")),
        ("ვალდებულია", ("ვალდებული", "ა"), ("ვალდებული", "ყოფნა")),
        ("კავშირშია", ("კავშირ", "ში", "ა"), ("კავშირი", "ში", "ყოფნა")),
        ("მომხმარებლებისთვის", ("მომხმარებლების", "თვის"), ("მომხმარებელი", "თვის")),
        ("რეკლამაში", ("რეკლამა", "ში"), ("რეკლამა", "ში")),
    ],
)
def test_bound_components_reconstruct_surface_and_keep_lemmas(form, components, lemmas):
    result = segment_word(form)
    assert result.status == "resolved"
    reading = result.candidates[0]
    assert tuple(part.form for part in reading.components) == components
    assert tuple(part.analysis.lemma for part in reading.components) == lemmas
    assert "".join(part.form for part in reading.components) == form


@pytest.mark.parametrize("form", ["მიმიღია", "ჩამომეჭრა", "გამოგიგზავნით"])
def test_known_finite_verbs_are_not_split_as_nominal_copulas(form):
    result = segment_word(form)
    assert result.status == "resolved"
    assert len(result.candidates[0].components) == 1
    component = result.candidates[0].components[0]
    assert component.form == form
    assert component.analysis.verb_form == "finite"


@pytest.mark.parametrize("form", ["უცნობია", "კავშირ", "რეკლამაშია."])
def test_segmentation_does_not_guess_unknown_bases_or_partial_matches(form):
    assert segment_word(form).status == "unknown"
    assert segment_word(form).candidates == ()


def test_genitive_emphatic_a_is_not_misread_as_a_copula():
    bases = {"ფერის": WordAnalysis("ფერი", "noun", "genitive")}
    assert segment_word("ფერისა", nominal_bases=bases).status == "unknown"
    assert segment_word("მომხმარებლებისა").status == "unknown"


def test_additional_nominal_base_reuses_segmentation_rules():
    bases = {"სახლ": WordAnalysis("სახლი", "noun")}
    result = segment_word("სახლშია", nominal_bases=bases)
    assert result.status == "resolved"
    assert tuple(part.form for part in result.candidates[0].components) == (
        "სახლ",
        "ში",
        "ა",
    )
    assert result.candidates[0].components[0].analysis.case == "dative"
    assert bases["სახლ"].case is None
    assert segment_word("სახლა", nominal_bases=bases).status == "unknown"


def test_postposition_rule_does_not_treat_an_adjective_as_a_nominal_head():
    assert segment_word("ბათილიში").status == "unknown"


def test_default_bound_examples_match_corpus_components():
    corpus = load_corpus(
        Path(__file__).resolve().parents[1] / "data/annotation_trial.json"
    )
    targets = {"ბათილია", "ვალდებულია", "კავშირშია", "მომხმარებლებისთვის", "რეკლამაში"}
    checked = set()
    for sentence in corpus["sentences"]:
        for token in sentence["tokens"]:
            if token["form"] not in targets:
                continue
            actual = segment_word(token["form"]).candidates[0].components
            assert [
                (c.form, c.analysis.lemma, c.analysis.part_of_speech) for c in actual
            ] == [
                (c["form"], c["lemma"], c["part_of_speech"])
                for c in token["components"]
            ]
            checked.add(token["form"])
    assert checked == targets
