"""Display unchanged summary sentences with their source context."""

import streamlit as st


def summary_view(summary):
    if summary["status"] != "summarized":
        return
    st.subheader("Extractive summary")
    st.caption(
        "Selects complementary evidence and reduces repetition. Source passages stay intact to preserve their conditions; the first passage can exceed the sentence target."
    )
    if summary.get("budget_exceeded"):
        st.info(
            f"Showing {len(summary['sentences'])} sentences for a target of {summary['target_sentences']}: the first source passage was kept whole."
        )
    if summary.get("omitted_passage_ids"):
        st.info(
            "Other potentially related retrieved passages were omitted within this target. Increase the target or review the search results for complementary information."
        )
    if summary.get("coverage_status") == "uncertain_relevance":
        st.info(
            "Coverage may be incomplete despite spare space: some requested topics did not match strongly enough. Increasing the target alone may not help; review the search evidence."
        )
    if summary.get("review_passage_ids"):
        st.caption(
            "Unselected search passages to review: "
            + ", ".join(summary["review_passage_ids"])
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
