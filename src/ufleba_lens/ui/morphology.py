"""Morphology analysis and form-generation views over an injected analyzer."""

import json

import streamlit as st

from ufleba_lens.morphology.nouns.fst import CASES, NUMBERS
from ufleba_lens.morphology.verbs.fst import SCREEVES
from ufleba_lens.semantics.context import inspect_context

_DEFAULT_LEMMAS = {
    "verb": "მიღება",
    "noun": "ნივთი",
    "adjective": "კარგი",
    "pronoun": "მე",
    "numeral": "ორი",
    "proper_noun": "თბილისი",
}


def analysis_view(get_analyzer):
    with st.form("analysis"):
        text = st.text_area(
            "Georgian text",
            value="ჩვენ თანხას დაგიბრუნებთ. გამოგიგზავნით დადასტურებას.",
            max_chars=3000,
        )
        submitted = st.form_submit_button("Analyze")
    if submitted:
        if not text.strip():
            st.session_state.pop("morphology_tokens", None)
            st.info("Enter a Georgian word or sentence.")
            return
        st.session_state["morphology_tokens"] = get_analyzer().analyze_text(text)
    tokens = st.session_state.get("morphology_tokens")
    if tokens is None:
        return
    st.caption(
        "Possible readings are listed together. Sentence context is needed to select one; inferred readings and unresolved source citations are labelled."
    )
    rows = []
    for token in tokens:
        for a in token["analyses"]:
            rows.append(
                {
                    "Word": token["form"],
                    "Lemma": a["lemma"],
                    "Part of speech": a["part_of_speech"].replace("_", " "),
                    "Features": "; ".join(
                        f"{key.replace('_', ' ')}: {value}"
                        for key, value in a["features"].items()
                    ),
                    "Segments": " + ".join(c["form"] for c in a["components"]),
                    "Stem + affixes": " | ".join(
                        dict.fromkeys(
                            " + ".join(
                                m["form"] or f"[{m['underlying']} omitted]"
                                for m in d["morphemes"]
                            )
                            for d in a.get("decompositions", [])
                        )
                    ),
                    "Breakdown status": a.get("decomposition_status", "unavailable"),
                    "Evidence": a["evidence"].replace("_", " "),
                    "Lemma mapping": (a["lemma_evidence"] or "").replace("_", " "),
                }
            )
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Breakdown status: complete = the rule explains the whole form; partial = the lexical host is opaque; unavailable = no supported internal split. Verb stems may include version/thematic material. JSON preserves underlying forms of omitted case markers."
        )
    unknown = list(dict.fromkeys(t["form"] for t in tokens if not t["analyses"]))
    if unknown:
        st.info("No lexical analysis: " + ", ".join(unknown))
    context = inspect_context(tokens)
    if context["verbs"] or context["references"]:
        with st.expander("Participants, polite plural & possible references"):
            st.caption(
                "Derived from the actual word analyses. Agreement can describe an unexpressed participant; it does not identify a person. A plural addressee can be one person addressed politely. Reference candidates are not resolved identities."
            )
            st.json(context, expanded=2)
    st.download_button(
        "Download analyses (JSON)",
        data=json.dumps(tokens, ensure_ascii=False, indent=2),
        file_name="morphology.json",
        mime="application/json",
    )


def generation_view(get_analyzer):
    kind = st.selectbox(
        "Word class", ("verb", "noun", "adjective", "pronoun", "numeral", "proper_noun")
    )
    with st.form("generation"):
        lemma = st.text_input(
            "Lemma",
            value=_DEFAULT_LEMMAS[kind],
        )
        number = st.selectbox("Number", NUMBERS)
        features = {"number": number}
        if kind == "verb":
            features.update(
                screeve=st.selectbox("Screeve (მწკრივი)", SCREEVES[:-1]),
                person=st.selectbox("Subject person", (1, 2, 3)),
            )
            st.caption(
                "Optional object filters require explicitly supported agreement. Leaving them unspecified may return several forms."
            )
            op = st.selectbox("Object person", ("unspecified", 1, 2, 3))
            on = st.selectbox("Object number", ("unspecified", *NUMBERS))
            if op != "unspecified":
                features["object_person"] = op
            if on != "unspecified":
                features["object_number"] = on
        else:
            features["case"] = st.selectbox("Case (ბრუნვა)", CASES)
        submitted = st.form_submit_button("Generate")
    if submitted:
        try:
            forms = get_analyzer().generate(lemma.strip(), kind, **features)
        except (TypeError, ValueError) as error:
            st.info(str(error))
            return
        if forms:
            st.write(" · ".join(forms))
        else:
            st.info("No supported form for this lemma and feature combination.")
