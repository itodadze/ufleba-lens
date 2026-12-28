"""Readable graph projections generated from extracted nodes and relationships."""

_ROLES = {
    "agent": "Actor · მოქმედი პირი",
    "patient": "Object · ობიექტი",
    "theme": "Topic/object · საგანი",
    "recipient": "Recipient · მიმღები",
    "instrument": "Means · საშუალება",
    "holder": "Holder · უფლების/ვალდებულების მქონე",
}
_SCOPES = {
    "required": "Required · სავალდებულო",
    "permitted": "Permitted · ნებადართული",
    "condition": "Condition · პირობა",
    "relative_description": "Description · აღწერა",
    "generic": "Statement · დებულება",
}
_RELATIONS = {
    "scope": "concerns / ეხება",
    "holder": "held by / ეკისრება ან ეკუთვნის",
    "antecedent": "IF / თუ",
    "consequent": "THEN / მაშინ",
    "coreference": "refers to / მიემართება",
    "first_event": "first action",
    "second_event": "second action",
    "method": "shared method / იგივე საშუალება",
    "reference_event": "counted from / ათვლა იწყება",
    "theme": "applies to / ეხება",
    "left": "actual quantity",
    "right": "compared quantity",
    "restriction": "restriction / შეზღუდვა",
    "statement": "statement / დებულება",
    "cause": "reason / მიზეზი",
    "timing": "timing / დრო",
}


def explain_graph(result):
    """Return role rows and scope/reference rows; never infer a new graph fact."""
    nodes = {n["id"]: n for n in result["nodes"]}
    forms = {t["id"]: t["form"] for t in result["tokens"]}

    def label(identifier):
        node = nodes[identifier]
        source = " ".join(forms[t] for t in node["tokens"])
        text = source if source == node["label"] else f"{source} ({node['label']})"
        if node["properties"].get("polarity") == "negative":
            text = "NOT / არა: " + text
        return text

    actions = []
    for node in nodes.values():
        if node["kind"] != "predicate":
            continue
        properties = node["properties"]
        row = {
            "Action / statement · მოქმედება / დებულება": label(node["id"]),
            "Status · სტატუსი": _SCOPES.get(
                properties.get("scope"), properties.get("scope", "Not specified")
            ),
            "Negated · უარყოფა": "Yes / კი"
            if properties.get("polarity") == "negative"
            else "No / არა",
        }
        for relation, title in _ROLES.items():
            values = [
                label(e["target"])
                for e in result["edges"]
                if e["source"] == node["id"] and e["relation"] == relation
            ]
            row[title] = "; ".join(values) or "Not extracted · არ არის გამოყოფილი"
        actions.append(row)
    qualifications = [
        {
            "Structure": label(e["source"]),
            "Relationship": _RELATIONS.get(
                e["relation"], e["relation"].replace("_", " ")
            ),
            "Connected to": label(e["target"]),
        }
        for e in result["edges"]
        if nodes[e["source"]]["kind"] in {"operator", "reference"}
        or e["relation"] in {"coreference", "timing"}
    ]
    return {"actions": actions, "qualifications": qualifications}
