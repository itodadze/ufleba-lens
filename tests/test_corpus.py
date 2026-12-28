"""Check the corpus contract with a small independent fixture and the real trial."""

import copy
import csv
import json
import re

import pytest

from tests import PROJECT_ROOT
from ufleba_lens.corpus import CorpusError, load_corpus, validate_corpus


def component(form, lemma, part_of_speech, features, component_id=1):
    return {
        "id": component_id,
        "form": form,
        "lemma": lemma,
        "part_of_speech": part_of_speech,
        "features": features,
        "review": {
            "status": "reviewed",
            "note": "Test annotation.",
            "references": ["https://universaldependencies.org/ka/"],
        },
    }


@pytest.fixture
def corpus():
    return {
        "schema_version": "1.0",
        "annotation_conventions": {
            "features": "Full names; omit inapplicable features.",
            "person_and_number": "Finite verb person and number describe its subject.",
            "lemmas": "Nominal citation forms and verbal nouns.",
            "participles": "Attributive participles use adjective + participle.",
        },
        "sentences": [
            {
                "id": "example-1",
                "text": "ნივთი ბათილია.",
                "genre": "legal",
                "modality": "written",
                "source": {
                    "url": None,
                    "location": "Authored test example",
                    "provenance": "authored",
                    "license": None,
                    "collected_on": "2026-12-24",
                },
                "context": "A structural test fixture, not legal evidence.",
                "tokens": [
                    {
                        "id": 1,
                        "form": "ნივთი",
                        "components": [
                            component(
                                "ნივთი",
                                "ნივთი",
                                "noun",
                                {"case": "nominative", "number": "singular"},
                            ),
                        ],
                    },
                    {
                        "id": 2,
                        "form": "ბათილია",
                        "components": [
                            component(
                                "ბათილი",
                                "ბათილი",
                                "adjective",
                                {"case": "nominative", "number": "singular"},
                            ),
                            component(
                                "ა",
                                "ყოფნა",
                                "auxiliary_verb",
                                {
                                    "person": 3,
                                    "number": "singular",
                                    "verb_form": "finite",
                                },
                                2,
                            ),
                        ],
                    },
                    {
                        "id": 3,
                        "form": ".",
                        "components": [component(".", ".", "punctuation", {})],
                    },
                ],
            }
        ],
    }


def write_corpus(tmp_path, corpus):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_preserves_data_and_does_not_mutate_it(tmp_path, corpus):
    before = copy.deepcopy(corpus)
    validate_corpus(corpus)
    assert corpus == before
    assert load_corpus(write_corpus(tmp_path, corpus)) == before


@pytest.fixture
def annotated_corpus():
    path = PROJECT_ROOT / "data/corpus/annotated.json"
    return load_corpus(path)


def test_annotations_cover_and_match_all_collected_sentences(annotated_corpus):
    path = PROJECT_ROOT / "data/corpus/sentences.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        collected = list(csv.DictReader(stream))
    collected_by_id = {sentence["id"]: sentence for sentence in collected}
    assert len(collected_by_id) == len(collected)
    data = annotated_corpus
    assert len(data["sentences"]) == len(collected) == 140
    assert [s["id"] for s in data["sentences"]] == [s["id"] for s in collected]
    for sentence in data["sentences"]:
        original = collected_by_id[sentence["id"]]
        assert sentence["text"] == original["text"]
        assert sentence["genre"] == original["genre"]
        assert sentence["modality"] == original["modality"]
        assert sentence["source"]["url"] == (original["source_url"] or None)
        assert sentence["source"]["provenance"] == original["provenance"]
        assert sentence["source"]["location"] == original["source_location"]
        assert sentence["source"]["license"] == (original["source_license"] or None)
        assert sentence["source"]["collected_on"] == original["collected_on"]
        assert sentence["context"] == original["context"]
    tokens = [t for s in data["sentences"] for t in s["tokens"]]
    assert len(tokens) == 2163
    assert sum(len(t["components"]) for t in tokens) == 2336
    copula = next(t for t in tokens if t["form"] == "ბათილია")
    assert [p["form"] for p in copula["components"]] == ["ბათილი", "ა"]
    verb = next(t for t in tokens if t["form"] == "გამოგიგზავნით")["components"][0]
    assert verb["features"]["number"] == "singular"
    assert verb["features"]["indirect_object_number"] == "plural"


def test_emphatic_noun_endings_are_not_split_as_copulas(annotated_corpus):
    tokens = {t["form"]: t for s in annotated_corpus["sentences"] for t in s["tokens"]}
    for form, case in [
        ("სიმარტივესა", "dative"),
        ("ფერისა", "genitive"),
        ("დღისა", "genitive"),
        ("დროსა", "dative"),
        ("ხელმისაწვდომობისა", "genitive"),
        ("მუხლითა", "instrumental"),
    ]:
        components = tokens[form]["components"]
        assert len(components) == 1
        assert components[0]["part_of_speech"] == "noun"
        assert components[0]["features"]["case"] == case
    assert [p["form"] for p in tokens["წელია"]["components"]] == ["წელი", "ა"]


def test_bound_postpositions_preserve_surface_words(annotated_corpus):
    tokens = {t["form"]: t for s in annotated_corpus["sentences"] for t in s["tokens"]}
    expected = {
        "რეკლამაში": ["რეკლამა", "ში"],
        "მომხმარებლებისთვის": ["მომხმარებლების", "თვის"],
        "დადებიდან": ["დადები", "დან"],
        "ხელშეკრულებაზე": ["ხელშეკრულება", "ზე"],
        "პროდუქტისგან": ["პროდუქტის", "გან"],
    }
    for form, parts in expected.items():
        assert [p["form"] for p in tokens[form]["components"]] == parts
        assert tokens[form]["components"][-1]["part_of_speech"] == "adposition"


def test_polite_request_distinguishes_subject_and_recipient(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "C02")
    words = {t["form"]: t["components"][0] for t in sentence["tokens"]}
    for form in ["შეგიძლიათ", "გამოგვიგზავნოთ"]:
        assert words[form]["features"]["person"] == 2
        assert words[form]["features"]["number"] == "plural"
    request = words["გამოგვიგზავნოთ"]["features"]
    assert request["indirect_object_person"] == 1
    assert request["indirect_object_number"] == "plural"
    assert words["ფოტო"]["features"]["case"] == "nominative"


@pytest.mark.parametrize(
    ("sentence_id", "form"),
    [
        ("L06", "მიმწოდებელმა"),
        ("I06", "პროცენტმა"),
        ("C04", "კურიერმა"),
        ("C06", "გამყიდველმა"),
        ("C08", "გამყიდველმა"),
    ],
)
def test_ergative_actors_are_not_labeled_nominative(
    annotated_corpus, sentence_id, form
):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == sentence_id)
    word = next(t for t in sentence["tokens"] if t["form"] == form)["components"][0]
    assert word["features"]["case"] == "ergative"


def test_customer_recipient_is_distinct_from_seller_subject(annotated_corpus):
    for sentence_id, form in [
        ("C04", "მომიტანა"),
        ("C06", "გამომიგზავნა"),
        ("C08", "მომაწოდა"),
    ]:
        sentence = next(
            s for s in annotated_corpus["sentences"] if s["id"] == sentence_id
        )
        word = next(t for t in sentence["tokens"] if t["form"] == form)["components"][0]
        assert word["features"]["person"] == 3
        assert word["features"]["number"] == "singular"
        assert word["features"]["indirect_object_person"] == 1
        assert word["features"]["indirect_object_number"] == "singular"


def test_authored_business_voice_resolves_request_subject_number(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "C07")
    request = sentence["tokens"][0]["components"][0]
    assert request["form"] == "გთხოვთ"
    assert request["features"]["person"] == 1
    assert request["features"]["number"] == "plural"
    assert request["features"]["indirect_object_person"] == 2
    assert request["features"]["indirect_object_number"] == "plural"
    assert "Authoring clarification" in sentence["context"]
    assert "institutional we" in sentence["context"]
    assert "does not uniquely identify subject number" in request["review"]["note"]
    customer = next(s for s in annotated_corpus["sentences"] if s["id"] == "C28")
    singular_request = next(t for t in customer["tokens"] if t["form"] == "გთხოვთ")[
        "components"
    ][0]
    assert singular_request["features"]["person"] == 1
    assert singular_request["features"]["number"] == "singular"
    assert singular_request["features"]["indirect_object_person"] == 2
    assert singular_request["features"]["indirect_object_number"] == "plural"


def test_genitive_predicates_preserve_noun_case_before_copula(annotated_corpus):
    for sentence_id, form, nominal in [
        ("L11", "ხარისხისაა", "ხარისხისა"),
        ("S14", "ხასიათისაა", "ხასიათისა"),
    ]:
        sentence = next(
            s for s in annotated_corpus["sentences"] if s["id"] == sentence_id
        )
        parts = next(t for t in sentence["tokens"] if t["form"] == form)["components"]
        assert [p["form"] for p in parts] == [nominal, "ა"]
        assert parts[0]["features"]["case"] == "genitive"
        assert parts[1]["part_of_speech"] == "auxiliary_verb"


def test_sending_verbs_use_context_for_subject_number(annotated_corpus):
    for sentence_id, form, number in [
        ("C03", "გამოგიგზავნით", "singular"),
        ("C11", "გამოგიგზავნეთ", "singular"),
        ("C12", "გამოგიგზავნით", "plural"),
        ("C24", "გამოგიგზავნით", "plural"),
        ("C29", "გამოგიგზავნით", "plural"),
        ("C33", "გამოგიგზავნით", "singular"),
    ]:
        sentence = next(
            s for s in annotated_corpus["sentences"] if s["id"] == sentence_id
        )
        word = next(t for t in sentence["tokens"] if t["form"] == form)["components"][0]
        assert word["features"]["person"] == 1
        assert word["features"]["number"] == number
        assert word["features"]["indirect_object_person"] == 2
        assert word["features"]["indirect_object_number"] == "plural"


def test_inflected_names_percentages_and_year_ranges_keep_their_boundaries(
    annotated_corpus,
):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "S13")
    words = {t["form"]: t["components"][0] for t in sentence["tokens"]}
    assert words["Taggart-ის"]["lemma"] == "Taggart"
    assert words["Taggart-ის"]["features"]["case"] == "genitive"
    assert words["2018-2020"]["part_of_speech"] == "numeral"
    assert words["40.3%-ით"]["lemma"] == "40.3%"
    assert words["40.3%-ით"]["features"]["case"] == "instrumental"


def test_perfect_verb_is_not_split_as_a_nominal_copula(annotated_corpus):
    for sentence_id, form, lemma in [
        ("C16", "მიმიღია", "მიღება"),
        ("C25", "მომითხოვია", "მოთხოვნა"),
        ("C33", "მიმიცია", "მიცემა"),
    ]:
        sentence = next(
            s for s in annotated_corpus["sentences"] if s["id"] == sentence_id
        )
        token = next(t for t in sentence["tokens"] if t["form"] == form)
        assert len(token["components"]) == 1
        word = token["components"][0]
        assert word["lemma"] == lemma
        assert word["part_of_speech"] == "verb"
        assert word["features"]["person"] == 1
        assert word["features"]["number"] == "singular"
        assert word["features"]["verb_form"] == "finite"


def test_noun_postposition_and_copula_can_share_one_surface_token(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "S19")
    token = next(t for t in sentence["tokens"] if t["form"] == "კავშირშია")
    parts = token["components"]
    assert [p["form"] for p in parts] == ["კავშირ", "ში", "ა"]
    assert [p["part_of_speech"] for p in parts] == [
        "noun",
        "adposition",
        "auxiliary_verb",
    ]
    assert parts[0]["features"]["case"] == "dative"
    assert parts[2]["lemma"] == "ყოფნა"


def test_month_noun_and_identically_spelled_postposition_remain_distinct(
    annotated_corpus,
):
    sentences = {s["id"]: s for s in annotated_corpus["sentences"]}
    month = next(t for t in sentences["I16"]["tokens"] if t["form"] == "თვის")
    recipient = next(t for t in sentences["L19"]["tokens"] if t["form"] == "მისთვის")
    assert month["components"][0]["lemma"] == "თვე"
    assert month["components"][0]["part_of_speech"] == "noun"
    assert month["components"][0]["features"]["case"] == "genitive"
    assert recipient["components"][-1]["lemma"] == "თვის"
    assert recipient["components"][-1]["part_of_speech"] == "adposition"


def test_polite_refund_command_has_customer_as_recipient(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "C20")
    word = next(t for t in sentence["tokens"] if t["form"] == "დამიბრუნეთ")[
        "components"
    ][0]
    assert word["features"]["person"] == 2
    assert word["features"]["number"] == "plural"
    assert word["features"]["indirect_object_person"] == 1
    assert word["features"]["indirect_object_number"] == "singular"


def test_causative_payment_lemma_keeps_the_causee_role(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "L21")
    word = next(t for t in sentence["tokens"] if t["form"] == "გადაახდევინოს")[
        "components"
    ][0]
    assert word["lemma"] == "გადახდევინება"
    assert word["features"]["person"] == 3
    assert word["features"]["number"] == "singular"
    assert word["features"]["indirect_object_person"] == 3
    assert word["features"]["indirect_object_number"] == "singular"


def test_perfect_reader_subject_and_modal_adverb_are_distinct(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "I21")
    words = {t["form"]: t for t in sentence["tokens"]}
    perfect = words["განგიხორციელებიათ"]["components"]
    assert len(perfect) == 1
    assert perfect[0]["features"]["person"] == 2
    assert perfect[0]["features"]["number"] == "plural"
    assert words["თქვენ"]["components"][0]["features"]["case"] == "dative"
    modal = words["შესაძლოა"]["components"]
    assert len(modal) == 1
    assert modal[0]["part_of_speech"] == "adverb"
    assert modal[0]["features"] == {}


def test_tu_distinguishes_conditional_and_alternative_uses(annotated_corpus):
    for sentence_id, expected in [
        ("L23", "subordinating_conjunction"),
        ("C22", "coordinating_conjunction"),
    ]:
        sentence = next(
            s for s in annotated_corpus["sentences"] if s["id"] == sentence_id
        )
        word = next(t for t in sentence["tokens"] if t["form"] == "თუ")["components"][0]
        assert word["part_of_speech"] == expected


def test_dative_percentage_is_not_an_uninflected_percent_symbol(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "S24")
    token = next(t for t in sentence["tokens"] if t["form"] == "23%-ს")
    assert len(token["components"]) == 1
    word = token["components"][0]
    assert word["lemma"] == "23%"
    assert word["part_of_speech"] == "numeral"
    assert word["features"]["case"] == "dative"


def test_temporal_tanave_uses_genitive_not_comitative_dative(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "I30")
    token = next(t for t in sentence["tokens"] if t["form"] == "გადახდისთანავე")
    nominal, postposition = token["components"]
    assert nominal["form"] == "გადახდის"
    assert nominal["features"]["case"] == "genitive"
    assert postposition["lemma"] == "თანავე"
    assert postposition["part_of_speech"] == "adposition"


def test_standard_lemmas_do_not_rewrite_source_typo_or_abbreviations(annotated_corpus):
    sentences = {s["id"]: s for s in annotated_corpus["sentences"]}
    words = {t["form"]: t for t in sentences["S29"]["tokens"]}
    assert "მომხარებელზე" in sentences["S29"]["text"]
    assert words["მომხარებელზე"]["components"][0]["form"] == "მომხარებელ"
    assert words["მომხარებელზე"]["components"][0]["lemma"] == "მომხმარებელი"
    assert words["მლნ"]["components"][0]["lemma"] == "მილიონი"
    example = next(t for t in sentences["I26"]["tokens"] if t["form"] == "მაგ.")
    assert example["components"][0]["lemma"] == "მაგალითად"
    assert example["components"][0]["part_of_speech"] == "adverb"


def test_recipient_word_does_not_automatically_mean_indirect_object(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "L29")
    words = {t["form"]: t["components"][0] for t in sentence["tokens"]}
    assert words["მიმღები"]["features"]["case"] == "nominative"
    assert "indirect_object_person" not in words["უზრუნველყოს"]["features"]
    assert "indirect_object_number" not in words["უზრუნველყოს"]["features"]


def test_explicit_plural_verb_agreement_is_preserved_for_inanimate_subject(
    annotated_corpus,
):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "S28")
    verb = next(t for t in sentence["tokens"] if t["form"] == "შეამცირეს")[
        "components"
    ][0]
    assert verb["features"]["person"] == 3
    assert verb["features"]["number"] == "plural"


def test_informing_organization_is_subject_and_reader_is_recipient(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "I34")
    word = next(t for t in sentence["tokens"] if t["form"] == "გაცნობოთ")["components"][
        0
    ]
    assert word["lemma"] == "ცნობება"
    assert word["features"]["person"] == 3
    assert word["features"]["number"] == "singular"
    assert word["features"]["indirect_object_person"] == 2
    assert word["features"]["indirect_object_number"] == "plural"


def test_charge_event_keeps_amount_subject_and_customer_recipient(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "C31")
    word = next(t for t in sentence["tokens"] if t["form"] == "ჩამომეჭრა")[
        "components"
    ][0]
    assert word["features"]["person"] == 3
    assert word["features"]["number"] == "singular"
    assert word["features"]["indirect_object_person"] == 1
    assert word["features"]["indirect_object_number"] == "singular"


def test_damatebit_distinguishes_attributive_and_adverbial_uses(annotated_corpus):
    for sentence_id, expected in [("C33", "adjective"), ("C35", "adverb")]:
        sentence = next(
            s for s in annotated_corpus["sentences"] if s["id"] == sentence_id
        )
        word = next(t for t in sentence["tokens"] if t["form"] == "დამატებით")[
            "components"
        ][0]
        assert word["part_of_speech"] == expected
        if expected == "adjective":
            assert word["features"]["case"] == "dative"
        else:
            assert word["features"] == {}


def test_ordinal_article_range_preserves_original_reference(annotated_corpus):
    sentence = next(s for s in annotated_corpus["sentences"] if s["id"] == "L31")
    token = next(t for t in sentence["tokens"] if t["form"] == "მე-9−მე-12")
    assert len(token["components"]) == 1
    word = token["components"][0]
    assert word["lemma"] == "მე-9−მე-12"
    assert word["part_of_speech"] == "numeral"
    assert word["features"]["case"] == "instrumental"


def test_decimal_and_slash_tokenization_preserves_content(annotated_corpus):
    sentences = {s["id"]: s for s in annotated_corpus["sentences"]}
    numeric_forms = [t["form"] for t in sentences["I06"]["tokens"]]
    assert "37.4" in numeric_forms
    assert "37" not in numeric_forms
    slash_forms = [t["form"] for t in sentences["L07"]["tokens"]]
    start = slash_forms.index("შეგროვების")
    assert slash_forms[start : start + 3] == ["შეგროვების", "/", "მოპოვების"]
    percent_forms = [t["form"] for t in sentences["S04"]["tokens"]]
    start = percent_forms.index("42")
    assert percent_forms[start : start + 2] == ["42", "%"]


@pytest.mark.parametrize(
    ("form", "part_of_speech"), [("?", "punctuation"), ("_", "symbol")]
)
def test_literal_punctuation_and_symbols_are_not_unknown_lemmas(
    corpus, form, part_of_speech
):
    sentence = corpus["sentences"][0]
    sentence["text"] = "ნივთი ბათილია" + form
    token = sentence["tokens"][-1]
    token["form"] = form
    token["components"][0].update(form=form, lemma=form, part_of_speech=part_of_speech)
    validate_corpus(corpus)


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("schema_version",), "2.0"),
        (("sentences",), []),
        (("sentences", 0, "tokens"), []),
        (("sentences", 0, "id"), " "),
        (("sentences", 0, "genre"), "news"),
        (("sentences", 0, "modality"), "audio"),
        (("sentences", 0, "source", "provenance"), "scraped"),
        (("sentences", 0, "source", "url"), "javascript:alert(1)"),
        (("sentences", 0, "source", "collected_on"), "2026-02-30"),
        (("sentences", 0, "source", "collected_on"), "20261224"),
        (("sentences", 0, "tokens", 0, "id"), True),
        (("sentences", 0, "tokens", 1, "id"), 1),
        (("sentences", 0, "tokens", 0, "components"), []),
        (("sentences", 0, "tokens", 1, "components", 1, "id"), 1),
        (("sentences", 0, "tokens", 0, "components", 0, "lemma"), "?"),
        (("sentences", 0, "tokens", 0, "components", 0, "part_of_speech"), "NOUN"),
        (("sentences", 0, "tokens", 0, "components", 0, "features", "case"), "Nom"),
        (("sentences", 0, "tokens", 0, "components", 0, "features", "number"), "Sing"),
        (
            ("sentences", 0, "tokens", 0, "components", 0, "review", "status"),
            "approved",
        ),
        (("sentences", 0, "tokens", 0, "components", 0, "review", "references"), []),
    ],
)
def test_bad_values_report_their_location(corpus, keys, value):
    target = corpus
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    with pytest.raises(CorpusError) as caught:
        validate_corpus(corpus)
    location = "$" + "".join(
        f"[{key}]" if isinstance(key, int) else f".{key}" for key in keys
    )
    assert str(caught.value).startswith(location)


@pytest.mark.parametrize("person", [True, "1", 0, 4, 1.0, None])
def test_person_requires_a_valid_integer(corpus, person):
    corpus["sentences"][0]["tokens"][1]["components"][1]["features"]["person"] = person
    with pytest.raises(CorpusError, match="integer person"):
        validate_corpus(corpus)


@pytest.mark.parametrize(
    ("keys", "field"),
    [
        ((), "sentences"),
        (("sentences", 0), "source"),
        (("sentences", 0, "tokens", 0), "components"),
        (("sentences", 0, "tokens", 0, "components", 0), "features"),
    ],
)
def test_missing_and_misspelled_fields_are_not_silently_ignored(corpus, keys, field):
    target = corpus
    for key in keys:
        target = target[key]
    target[field + "_typo"] = target.pop(field)
    with pytest.raises(CorpusError, match=f"missing fields: {field}"):
        validate_corpus(corpus)


def test_unknown_feature_is_rejected(corpus):
    corpus["sentences"][0]["tokens"][0]["components"][0]["features"]["numbers"] = (
        "singular"
    )
    with pytest.raises(CorpusError, match="unknown fields: numbers"):
        validate_corpus(corpus)


@pytest.mark.parametrize(
    "screeve", ["present", "future", "aorist", "first_perfect", "optative"]
)
def test_optional_screeve_is_valid_for_finite_forms(corpus, screeve):
    # Shape/vocabulary validation is independent of linguistic correctness.
    features = corpus["sentences"][0]["tokens"][1]["components"][1]["features"]
    features["screeve"] = screeve
    validate_corpus(corpus)


@pytest.mark.parametrize("screeve", ["Fut", "", None, 1])
def test_screeve_rejects_invalid_labels(corpus, screeve):
    features = corpus["sentences"][0]["tokens"][1]["components"][1]["features"]
    features["screeve"] = screeve
    with pytest.raises(CorpusError, match=r"features\.screeve"):
        validate_corpus(corpus)


@pytest.mark.parametrize("verb_form", [None, "participle"])
def test_screeve_requires_a_finite_form(corpus, verb_form):
    features = corpus["sentences"][0]["tokens"][1]["components"][1]["features"]
    features["screeve"] = "future"
    if verb_form is None:
        features.pop("verb_form")
    else:
        features["verb_form"] = verb_form
    with pytest.raises(CorpusError, match="requires verb_form=finite"):
        validate_corpus(corpus)


def test_recipient_features_must_be_paired(corpus):
    corpus["sentences"][0]["tokens"][1]["components"][1]["features"][
        "indirect_object_person"
    ] = 2
    with pytest.raises(CorpusError, match="must appear together"):
        validate_corpus(corpus)


def test_component_reconstruction(corpus):
    corpus["sentences"][0]["tokens"][1]["components"][1]["form"] = "არის"
    with pytest.raises(CorpusError, match="reconstruct the token"):
        validate_corpus(corpus)


@pytest.mark.parametrize(
    "edit", ["wrong_form", "missing_punctuation", "reordered_tokens"]
)
def test_tokens_must_cover_the_sentence_in_order(corpus, edit):
    tokens = corpus["sentences"][0]["tokens"]
    if edit == "wrong_form":
        tokens[0]["form"] = tokens[0]["components"][0]["form"] = "სხვა"
    elif edit == "missing_punctuation":
        tokens.pop()
    else:
        tokens[0], tokens[1] = tokens[1], tokens[0]
        for index, token in enumerate(tokens, 1):
            token["id"] = index
    with pytest.raises(CorpusError, match=r"sentence text|unannotated text"):
        validate_corpus(corpus)


def test_whitespace_between_tokens_is_preserved(corpus):
    corpus["sentences"][0]["text"] = "  ნივთი\nბათილია.  "
    validate_corpus(corpus)


@pytest.mark.parametrize("text", ["English only.", "ნივთი ბათილია. e\u0301"])
def test_georgian_script_and_unicode_normalization(corpus, text):
    corpus["sentences"][0]["text"] = text
    with pytest.raises(CorpusError, match=r"Georgian|NFC"):
        validate_corpus(corpus)


@pytest.mark.parametrize("duplicate", ["id", "text"])
def test_duplicate_sentences(corpus, duplicate):
    second = copy.deepcopy(corpus["sentences"][0])
    if duplicate == "text":
        second["id"] = "example-2"
        second["text"] = "  ნივთი\nბათილია.  "
    corpus["sentences"].append(second)
    label = "ID" if duplicate == "id" else "text"
    with pytest.raises(CorpusError, match=f"duplicate sentence {label}"):
        validate_corpus(corpus)


def test_quoted_text_requires_a_source_url(corpus):
    corpus["sentences"][0]["source"]["provenance"] = "quoted"
    with pytest.raises(CorpusError, match="required for quoted"):
        validate_corpus(corpus)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"{broken", "line 1"),
        (b"\xff", "utf-8"),
        (b'{"schema_version":"1.0","schema_version":"2.0"}', "duplicate JSON key"),
        (b'{"sentences":NaN}', "invalid JSON constant"),
        (b"[]", "must be an object"),
    ],
)
def test_load_failures_include_the_file_path(tmp_path, raw, message):
    path = tmp_path / "broken.json"
    path.write_bytes(raw)
    with pytest.raises(CorpusError, match=re.escape(message)) as caught:
        load_corpus(path)
    assert str(caught.value).startswith(str(path))


def test_missing_file(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(CorpusError, match=r"missing\.json"):
        load_corpus(path)


@pytest.mark.parametrize("value", [None, [], 1, {1: "non-string key"}])
def test_wrong_root_types_raise_corpus_errors(value):
    with pytest.raises(CorpusError, match="object with string keys"):
        validate_corpus(value)


def test_validator_does_not_claim_to_check_grammar(corpus):
    # A valid label may be wrong in context; human review handles grammar.
    corpus["sentences"][0]["tokens"][0]["components"][0]["features"]["case"] = (
        "ergative"
    )
    validate_corpus(corpus)
