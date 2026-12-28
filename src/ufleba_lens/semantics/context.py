"""Agreement and reference diagnostics over real morphology, not seed lookups.

Agreement alternatives stay paired. A grammatical plural does not determine
human headcount. Automatically detected antecedents are candidates, not asserted
identities: agreement alone cannot establish reference or discourse scope.
"""

from ufleba_lens.lexicon.grammar import default_lexicon
from ufleba_lens.text import Token, normalize, quoted_token_indices

_REFERENCES = {
    **dict.fromkeys(("მის", "მისი", "მისთვის", "მას"), "singular"),
    **dict.fromkeys(("მათი", "მათთვის", "მათ", "ისინი"), "plural"),
}
_BOUNDARIES = {".", "!", "?", ";", ",", "და", "ან", "თუ", "მაგრამ", "რომ"}
_WEAK = {"source_form_of", "source_spelling_variant"}


def _agreement(person, number):
    if person is None and number is None:
        return None
    return {"person": person, "grammatical_number": number}


def inspect_context(tokens):
    """Consume analyzer JSON; retain uncertainty independently of graph support."""
    verbs, references, mentions = [], [], []
    subjects = {
        p.form: (p.person, p.number) for p in default_lexicon().personal_pronouns
    }
    forms = [normalize(t["form"]) for t in tokens]
    quoted = quoted_token_indices(
        [Token(t["form"], t["start"], t["end"]) for t in tokens]
    )
    for index, token in enumerate(tokens):
        if index in quoted:
            continue
        values = [a for a in token["analyses"] if a.get("evidence") not in _WEAK]
        form = forms[index]
        if form in _REFERENCES and any(
            a["part_of_speech"] == "pronoun" for a in values
        ):
            number = _REFERENCES[form]
            candidates = [
                m for m in mentions if number in m["numbers"] or None in m["numbers"]
            ]
            references.append(
                {
                    "token": index + 1,
                    "form": token["form"],
                    "status": "candidate_only"
                    if len(candidates) == 1
                    else "ambiguous"
                    if candidates
                    else "unresolved",
                    "candidates": [
                        {"token": m["token"], "form": m["form"]} for m in candidates
                    ],
                    "note": "Agreement-compatible preceding mentions only; identity, binding and discourse eligibility are not established.",
                }
            )
        nouns = [a for a in values if a["part_of_speech"] in {"noun", "proper_noun"}]
        if nouns and all(
            a["part_of_speech"] in {"noun", "proper_noun", "adjective"} for a in values
        ):
            mentions.append(
                {
                    "token": index + 1,
                    "form": token["form"],
                    "numbers": {a["features"].get("number") for a in nouns},
                }
            )
        finite = [
            a
            for a in values
            if a["features"].get("verb_form") == "finite"
            and a["part_of_speech"] == "verb"
        ]
        if not finite:
            continue
        left = max((i + 1 for i in range(index) if forms[i] in _BOUNDARIES), default=0)
        right = next(
            (i for i in range(index + 1, len(tokens)) if forms[i] in _BOUNDARIES),
            len(tokens),
        )
        explicit = [
            (i, subjects[forms[i]])
            for i in range(left, right)
            if forms[i] in subjects and i not in quoted
        ]
        alternatives = []
        for reading in finite:
            f = reading["features"]
            subject = _agreement(f.get("person"), f.get("number"))
            direct = _agreement(f.get("object_person"), f.get("object_number"))
            recipient = _agreement(
                f.get("indirect_object_person"), f.get("indirect_object_number")
            )
            # Never assign an explicit pronoun to subject if it may be an object.
            roles = [
                (f.get("person"), f.get("number")),
                (f.get("object_person"), f.get("object_number")),
                (f.get("indirect_object_person"), f.get("indirect_object_number")),
            ]
            roles = [(p, n) for p, n in roles if p is not None or n is not None]
            compatible = all(
                not roles
                or any(
                    person in {None, p} and number in {None, n}
                    for person, number in roles
                )
                for _, (p, n) in explicit
            )
            if explicit and not compatible:
                continue
            alternative = {
                "screeve": f.get("screeve"),
                "subject": subject,
                "object": direct,
                "indirect_object": recipient,
            }
            address = []
            for role, agreement in (
                ("subject", subject),
                ("object", direct),
                ("indirect_object", recipient),
            ):
                if agreement and agreement["person"] == 2:
                    number = agreement["grammatical_number"]
                    address.append(
                        {
                            "role": role,
                            "possible_real_counts": ["one", "multiple"]
                            if number == "plural"
                            else ["one"]
                            if number == "singular"
                            else ["unknown"],
                            "register": "undetermined",
                        }
                    )
            alternative["address"] = address
            if alternative not in alternatives:
                alternatives.append(alternative)
        verbs.append(
            {
                "token": index + 1,
                "form": token["form"],
                "status": "resolved_agreement"
                if len(alternatives) == 1
                else "ambiguous"
                if alternatives
                else "conflicting_or_unresolved",
                "alternatives": alternatives,
                "explicit_pronouns": [tokens[i]["form"] for i, _ in explicit],
                "note": "Agreement describes possible participants, including unexpressed ones; it does not supply names or establish syntactic roles. Alternatives remain paired. Plural address does not establish headcount.",
            }
        )
    return {"verbs": verbs, "references": references}
