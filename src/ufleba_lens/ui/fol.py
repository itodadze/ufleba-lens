"""Explain controlled formulas with source provenance and grammar derivations."""

import json

import streamlit as st

from ufleba_lens.fol.examples import load_examples
from ufleba_lens.fol.translator import translate


def fol_view(root, version):
    st.subheader("Georgian → first-order logic")
    st.caption(
        "A controlled grammar covers five construction families and a small reviewed vocabulary. Formula translation describes meaning; it does not verify truth or legal validity."
    )
    try:
        examples = load_examples(root)
    except (OSError, ValueError) as error:
        st.error(f"Could not load logic examples: {error}")
        return
    by_id = {e.id: e for e in examples}
    identifier = st.selectbox(
        "Logic example",
        tuple(by_id),
        index=min(3, len(by_id) - 1),
        format_func=lambda key: f"{key} · {by_id[key].construction}",
    )
    example = by_id[identifier]
    if example.origin == "authored":
        st.caption(
            "Example provenance: authored grammar exercise; not a corpus quotation or a legal claim."
        )
    else:
        st.caption(
            f"Example provenance: corpus quotation {example.sentence_id} · {example.source['location']}"
        )
    with st.form("fol_translation"):
        text = st.text_area(
            "Sentence to formalize",
            value=example.text,
            key=f"fol_text_{identifier}",
            max_chars=1000,
        )
        submitted = st.form_submit_button("Translate to logic")
    request = (identifier, text, version)
    if submitted:
        st.session_state.pop("fol_result", None)
        result = translate(text).to_dict()
        st.session_state["fol_result"] = result
        st.session_state["fol_request"] = request
    if st.session_state.get("fol_request") != request:
        return
    result = st.session_state.get("fol_result")
    if result is None:
        return
    if result["status"] == "supported":
        st.code(result["unicode"], language=None)
        st.caption("∀ = ყველა · ∃ = არსებობს · ¬ = არ · ∧ = და · → = თუ…მაშინ")
        st.dataframe(
            [
                {"Symbol": symbol, "Meaning (ქართული)": meaning}
                for symbol, meaning in result["glossary"].items()
            ],
            hide_index=True,
            width="stretch",
        )
        for note in result["notes"]:
            st.caption(note)
        with st.expander("Grammar derivation & source spans"):
            st.json(result["syntax"])
        with st.expander("ASCII formula & syntax tree"):
            st.code(result["ascii"], language=None)
            st.json(result["formula"])
        if text == example.text:
            st.write(example.explanation)
            if example.source:
                st.markdown(
                    f"[Stored source]({example.source['url']}) · {example.source['location']}"
                )
                st.write(example.context)
                st.caption(
                    "Source snapshot collected: " + example.source["collected_on"]
                )
        else:
            st.caption(
                "Edited text: an authored variation with no inherited source citation."
            )
    else:
        st.info(
            "No formula: quantifier/negation scope is ambiguous."
            if result["status"] == "ambiguous"
            else "No formula: the sentence is outside the supported grammar."
        )
        for note in result["notes"]:
            st.caption(note)
    # Edited text must never inherit a quotation's provenance.
    payload = {
        **result,
        "example_provenance": {
            "id": example.id,
            "origin": example.origin,
            "sentence_id": example.sentence_id,
            "source": example.source,
            "context": example.context,
        }
        if text == example.text
        else None,
    }
    st.download_button(
        "Download logic result (JSON)",
        json.dumps(payload, ensure_ascii=False, indent=2),
        file_name="logic-result.json",
        mime="application/json",
    )
