"""Inspectable Phase 3 demo with separate raw and reviewed input paths."""

import json

import streamlit as st

from ufleba_lens.semantics.analyzer import analyze
from ufleba_lens.semantics.explanation import explain_graph
from ufleba_lens.semantics.raw import analyze_text
from ufleba_lens.semantics.references import load_references


def dependency_dot(result):
    lines = ['digraph dependencies { graph [rankdir="LR"]; node [shape="box"];']
    for token in result["tokens"]:
        lines.append(
            f"t{token['id']} [label={json.dumps(str(token['id']) + '. ' + token['form'], ensure_ascii=False)}];"
        )
    for dep in result["dependencies"]:
        if dep["head"]:
            lines.append(
                f"t{dep['head']} -> t{dep['dependent']} [label={json.dumps(dep['relation'])}];"
            )
    return "\n".join([*lines, "}"])


def meaning_dot(result):
    shapes = {
        "entity": "box",
        "predicate": "ellipse",
        "operator": "diamond",
        "reference": "note",
        "value": "box",
    }
    lines = ['digraph meaning { graph [rankdir="LR"];']
    for node in result["nodes"]:
        label = node["label"]
        properties = node["properties"]
        if properties:
            label += "\n" + ", ".join(
                f"{k}: {v}" for k, v in properties.items() if k != "actuality"
            )
        lines.append(
            f"{json.dumps(node['id'])} [shape={shapes[node['kind']]}, label={json.dumps(label, ensure_ascii=False)}];"
        )
    for edge in result["edges"]:
        lines.append(
            f"{json.dumps(edge['source'])} -> {json.dumps(edge['target'])} [label={json.dumps(edge['relation'])}];"
        )
    return "\n".join([*lines, "}"])


def morphology_trace(result):
    with st.expander("FST readings & contextual selection"):
        selection = result["selection"]
        st.caption(
            f"Checked {selection['checked']} of {selection['combinations']} structural combinations. "
            + selection["note"]
        )
        rows = []
        for token in result["morphology"]:
            for i, reading in enumerate(token["analyses"]):
                rows.append(
                    {
                        "Token": f"{token['id']}. {token['form']}",
                        "Lemma": reading["lemma"],
                        "Part of speech": reading["part_of_speech"],
                        "Features": json.dumps(reading["features"], ensure_ascii=False),
                        "Evidence": reading["evidence"],
                        "Compatible with graph": i in token["compatible_indices"],
                    }
                )
            if not token["analyses"]:
                rows.append(
                    {
                        "Token": f"{token['id']}. {token['form']}",
                        "Lemma": "No FST reading",
                    }
                )
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")


def semantics_view(root, load_morphology):
    try:
        references = load_references(root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Could not load the semantic examples: {error}")
        return
    examples = {r.sentence["id"]: r.sentence for r in references}
    selected = st.selectbox(
        "Meaning example",
        tuple(examples),
        format_func=lambda sid: sid + " · " + examples[sid]["text"][:65] + "…",
    )
    sentence = examples[selected]
    mode = st.radio(
        "Meaning input", ("Automatic FST", "Reviewed annotations"), horizontal=True
    )
    if mode == "Automatic FST":
        text = st.text_area(
            "Sentence to understand",
            sentence["text"],
            max_chars=3000,
            key=f"meaning_text_{selected}",
        )
    else:
        text = sentence["text"]
        st.write(text)
    st.caption(
        "Supported legal constructions include simple permissions and obligations. Automatic mode uses FST candidates and contextual constraints; reviewed mode supplies corpus word labels. Extracted events are not asserted to have happened."
    )
    request = (selected, mode, text)
    if st.button("Analyze sentence meaning"):
        if mode == "Automatic FST":
            morphology = load_morphology()
            with st.spinner("Selecting FST readings and building the meaning graph…"):
                result = analyze_text(text, morphology).to_dict()
        else:
            result = analyze(sentence).to_dict()
        st.session_state["meaning_result"] = result
        st.session_state["meaning_request"] = request
    if st.session_state.get("meaning_request") != request:
        return
    result = st.session_state.get("meaning_result")
    if result is None:
        return
    st.caption(
        "Analysis: "
        + result["status"]
        + " · input: "
        + result["input_mode"]
        + " · rule: "
        + (result["rule"] or "none")
    )
    if result["input_mode"] == "automatic_fst":
        morphology_trace(result)
        context = result.get("context", {})
        if context.get("verbs") or context.get("references"):
            with st.expander("Participant agreement & possible references"):
                st.json(context, expanded=2)
    st.download_button(
        "Download meaning graph (JSON)",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name=f"meaning-{selected}.json",
        mime="application/json",
    )
    if not result["nodes"]:
        for note in result["notes"]:
            st.info(note)
        return
    plain, syntax, meaning, senses = st.tabs(
        ["Plain meaning", "Dependencies", "Meaning graph", "References & senses"]
    )
    with plain:
        explanation = explain_graph(result)
        st.caption(
            "Generated from this graph: who does what, for whom, and under which scope. Not extracted means unknown here; it does not prove a participant is absent."
        )
        if explanation["actions"]:
            for action in explanation["actions"]:
                st.write(
                    "**"
                    + action["Action / statement · მოქმედება / დებულება"]
                    + "** — "
                    + action["Status · სტატუსი"]
                )
                st.caption("Negated · უარყოფა: " + action["Negated · უარყოფა"])
                roles = [
                    {"Role · როლი": key, "Participant · მონაწილე": value}
                    for key, value in action.items()
                    if key
                    not in {
                        "Action / statement · მოქმედება / დებულება",
                        "Status · სტატუსი",
                        "Negated · უარყოფა",
                    }
                    and not value.startswith("Not extracted")
                ]
                if roles:
                    st.dataframe(roles, hide_index=True, width="stretch")
        if explanation["qualifications"]:
            st.write("Conditions, obligations, permissions & references")
            st.dataframe(
                explanation["qualifications"], hide_index=True, width="stretch"
            )
        st.caption(
            "These relationships describe the sentence. A required or permitted action is not asserted to have happened. IF/THEN rows belong to the same named condition; keep them together."
        )
        if text == sentence["text"]:
            st.caption(
                "Reviewed interpretation of this example, supplied as a readable reference alongside the generated graphs."
            )
            for i, line in enumerate(
                next(r for r in references if r.sentence["id"] == selected).explanation,
                1,
            ):
                st.write(f"{i}. {line}")
        else:
            st.info(
                "The explanation above is generated from the extracted graph. This edited sentence has no additional manually reviewed interpretation."
            )
        st.caption(
            "The dependency graph is a simplified surface-token analysis. The meaning graph separately records actions, roles, conditions and references."
        )
    with syntax:
        st.caption(
            "Arrows run from grammatical head to dependent. Bound word components remain in their surface tokens."
        )
        st.graphviz_chart(dependency_dot(result), width="stretch")
    with meaning:
        st.caption(
            "agent = მოქმედი პირი · patient = ზემოქმედების ობიექტი · recipient = მიმღები · instrument = საშუალება. Diamonds represent scope operators such as permission and condition."
        )
        st.graphviz_chart(meaning_dot(result), width="stretch")
        labels = {n["id"]: n["label"] for n in result["nodes"]}
        st.dataframe(
            [
                {
                    "From": labels[e["source"]],
                    "Relation": e["relation"],
                    "To": labels[e["target"]],
                }
                for e in result["edges"]
            ],
            hide_index=True,
            width="stretch",
        )
    with senses:
        for decision in result["decisions"]:
            forms = " ".join(
                result["tokens"][i - 1]["form"] for i in decision["tokens"]
            )
            st.write(f"**{forms} → {decision['interpretation']}**")
            st.write(decision["reason"])
    if result["unattached_tokens"]:
        st.info(
            "Unattached tokens: " + ", ".join(map(str, result["unattached_tokens"]))
        )
