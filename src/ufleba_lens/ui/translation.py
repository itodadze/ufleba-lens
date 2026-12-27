"""Text-only bilingual demo with lazy local-model loading and explicit checks."""

import json

import streamlit as st

from ufleba_lens.translation.neural import ModelUnavailable
from ufleba_lens.translation.pretrained import MODEL_REVISIONS, PretrainedTranslator
from ufleba_lens.translation.references import load_checks
from ufleba_lens.translation.service import Translator

_EXAMPLES = ("D15", "D08", "D09", "D10", "D11", "D17", "D07", "D04", "D05")
_BROAD_EXAMPLES = {
    "Damaged delivery": {
        "ka": "ინტერნეტით შეკვეთილი ნივთი დაზიანებული ჩამოვიდა.",
        "en": "The item ordered online arrived damaged.",
    },
    "Wrong product": {
        "ka": "შავი ყურსასმენები შევუკვეთე, მაგრამ გამყიდველმა თეთრი დინამიკი გამომიგზავნა.",
        "en": "I ordered black headphones, but the seller sent me a white speaker.",
    },
    "Refund request": {
        "ka": "დამატებით ჩამოჭრილი თანხის დაბრუნებას ვითხოვ, ხოლო შეკვეთილი ნივთის მიღება კვლავ მინდა.",
        "en": "I request a refund of the extra amount charged, and I still want to receive the item I ordered.",
    },
}
_METHODS = {
    "General + checked rules": "hybrid",
    "Pretrained model only": "neural",
    "Controlled rules only": "controlled",
}


@st.cache_resource(show_spinner="Preparing local translation…")
def load_translator(root, revision):
    return PretrainedTranslator.from_project(root)


def translation_view(root, version):
    st.subheader("Georgian ↔ English text translation")
    st.caption(
        "Checked rules handle supported constructions; local pretrained models translate broader wording. Meaning checks are limited and their availability is shown for every result."
    )
    try:
        book = load_checks(root)
        examples = {c["id"]: c for c in book["development"] if c["id"] in _EXAMPLES}
    except (OSError, ValueError) as error:
        st.error(f"Could not load translation examples: {error}")
        return
    direction = st.radio(
        "Translation direction",
        ("Georgian → English", "English → Georgian"),
        horizontal=True,
    )
    source, target = ("ka", "en") if direction == "Georgian → English" else ("en", "ka")
    method_label = st.radio("Translation method", tuple(_METHODS), horizontal=True)
    method = _METHODS[method_label]
    examples.update(_BROAD_EXAMPLES)
    keys = tuple(k for k in _EXAMPLES if k in examples) + tuple(_BROAD_EXAMPLES)
    if not keys:
        st.error("No compatible translation examples are configured.")
        return
    identifier = st.selectbox("Text translation example", keys)
    example = examples[identifier]
    st.caption(
        "Example inputs and English references are for demonstration; generated English is not an official legal translation."
    )
    with st.form("text_translation"):
        text = st.text_area(
            "Text to translate",
            value=example[source],
            key=f"mt_{source}_{identifier}",
            max_chars=1500,
        )
        submitted = st.form_submit_button("Translate text")
    request = (source, target, identifier, text, version, method)
    if submitted:
        st.session_state.pop("text_translation_result", None)
        try:
            translator = Translator(lambda: load_translator(root, MODEL_REVISIONS))
            with st.spinner("Translating and checking…"):
                result = translator.translate(text, source, target, method=method)
        except (ModelUnavailable, OSError, RuntimeError) as error:
            st.error(f"Could not run local translation: {error}")
            return
        st.session_state["text_translation_result"] = result
        st.session_state["text_translation_request"] = request
    if st.session_state.get("text_translation_request") != request:
        return
    result = st.session_state.get("text_translation_result")
    if result is None:
        return
    if result.get("translation"):
        st.subheader("Translated text")
        st.write(result["translation"])
        st.caption(
            "Method: "
            + (
                "local pretrained translation model"
                if result["method"] == "pretrained"
                else "controlled semantic transfer + noun FST"
            )
        )
        if result.get("target_meaning_checked"):
            st.caption(
                "Both sentences parse to the same represented meaning. This is a limited consistency check, not proof of translation accuracy."
            )
        for warning in result["checks"]["warnings"]:
            st.warning(warning)
        with st.expander("Translation checks"):
            st.json(result["checks"])
            if result.get("model"):
                st.json(result["model"])
        with st.expander("Shared meaning & assumptions"):
            if result.get("meaning"):
                st.json(result["meaning"])
            st.caption(result["note"])
            st.caption(
                "The controlled grammar reads normative must/may as obligation/permission. Pretrained models can mistranslate legal details; generated text is not an official legal translation."
            )
    else:
        st.info(
            "No translation: unresolved ambiguity."
            if result["status"] == "ambiguous"
            else "No translation: input could not be processed."
        )
        st.caption(result["reason"])
    st.download_button(
        "Download text translation (JSON)",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="text-translation.json",
        mime="application/json",
    )
