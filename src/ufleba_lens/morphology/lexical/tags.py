"""Decode lexical source tags and filter pronoun-table rows."""

import re

CASE_TAGS = dict(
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
        strict=False,
    )
)

SOURCE_PARTS_OF_SPEECH = {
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

PERSON_TAGS = {"first-person": 1, "second-person": 2, "third-person": 3}

PERSONAL_PRONOUNS = {
    "მე": (1, "singular"),
    "შენ": (2, "singular"),
    "ჩვენ": (1, "plural"),
    "თქვენ": (2, "plural"),
    "ის": (3, None),
    "იგი": (3, None),
    "ისინი": (3, "plural"),
    "იგინი": (3, "plural"),
}


def pronoun_row_matches(headword, tags):
    """The l-self template repeats OTHER pronouns, not only this headword."""
    features = features_from_tags(tags)
    if headword in PERSONAL_PRONOUNS:
        person, number = PERSONAL_PRONOUNS[headword]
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


def valid_word(value):
    return (
        isinstance(value, str)
        and bool(value)
        and not any(c.isspace() for c in value)
        and value not in {"-", "?", "_", "<unknown>", "UNKNOWN"}
    )


def features_from_tags(tags):
    features = {}
    tags = set(tags)
    for category, values in (("number", {"singular", "plural"}),):
        matching = tags & values
        if len(matching) == 1:
            features[category] = next(iter(matching))
    people = tags & PERSON_TAGS.keys()
    if len(people) == 1:
        features["person"] = PERSON_TAGS[next(iter(people))]
    if "participle" in tags:
        features["verb_form"] = "participle"
    return features


def parse_katag_tag(tag, lemma, proper_names):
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
        if match[2] in CASE_TAGS:
            features["case"] = CASE_TAGS[match[2]]
        elif match[2] == "U":
            features["usage"] = "attributive_oblique"
    return pos, features
