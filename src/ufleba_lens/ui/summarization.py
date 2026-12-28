"""Display unchanged summary sentences with their source context."""

import streamlit as st


def summary_view(summary):
    if summary["status"] != "summarized":
        return
    st.subheader("Extractive summary")
    st.caption(
        "Query coverage keeps the summary on topic; TextRank ranks equally matching passages. Original sentences stay together with their passage context, so the target length may be exceeded."
    )
    for sentence in summary["sentences"]:
        st.write(sentence["text"])
        st.caption("Source passage: " + sentence["passage_id"])
    for passage in summary["passages"]:
        if passage["source"]["kind"] == "research":
            st.caption("Research scope · კვლევის ფარგლები: " + passage["context"])
    with st.expander("Summary sources & context"):
        for passage in summary["passages"]:
            st.markdown(
                f"**{passage['id']}** · [{passage['source']['title']}]({passage['source']['url']})"
            )
            st.caption(" · ".join(passage["source_locations"]))
            st.write(passage["context"])
            st.caption(
                "Source snapshot collected: " + passage["source"]["collected_on"]
            )
