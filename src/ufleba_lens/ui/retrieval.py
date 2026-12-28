"""Compare lexical, vector and hybrid search with quoted, cited evidence."""

import json

import streamlit as st

from ufleba_lens.retrieval.tokenizer import SearchTokenizer
from ufleba_lens.summarization.extractive import summarize
from ufleba_lens.ui.summarization import summary_view


def search_view(load_index, version):
    st.subheader("Search consumer-rights passages")
    st.caption(
        "Compare BM25 keywords, vector similarity and hybrid search over consumer-rights evidence and scoped research findings. Results are source quotations, not generated answers."
    )
    with st.form("passage_search"):
        query = st.text_input(
            "Search Georgian passages", "კომერციული გარანტია", max_chars=500
        )
        method_label = st.radio(
            "Search method", ("Hybrid", "BM25", "Vector similarity"), horizontal=True
        )
        method = {"Hybrid": "hybrid", "BM25": "bm25", "Vector similarity": "vector"}[
            method_label
        ]
        matching = st.radio(
            "Word matching",
            ("Georgian lemmas", "Exact word forms"),
            horizontal=True,
            help="Used by BM25 and hybrid search. Vector embeddings always use the original text.",
        )
        limit = st.slider("Number of results", min_value=1, max_value=10, value=5)
        summary_target = st.slider(
            "Summary target (sentences)", min_value=1, max_value=6, value=3
        )
        submitted = st.form_submit_button("Search passages")
    request = (query, method, matching, limit, summary_target, version)
    if submitted:
        st.session_state.pop("passage_search_result", None)
        if not SearchTokenizer()(query):
            st.info("Enter useful search words, for example: საქონლის მიწოდების ვადა")
            return
        try:
            index = load_index(matching == "Georgian lemmas", method)
            decision = (
                index.inspect(query, limit=limit) if hasattr(index, "inspect") else None
            )
            hits = decision["hits"] if decision else index.search(query, limit=limit)
            tokenizer = getattr(getattr(index, "bm25", index), "tokenizer", None)
            summary = summarize(
                (h.passage for h in hits),
                query=query,
                target_sentences=summary_target,
                tokenizer=tokenizer,
            )
            result = {
                "query": query,
                "query_terms": index.query_terms(query),
                "method": index.method,
                **index.metadata,
                "passage_count": len(index.passages),
                "hits": [h.to_dict() for h in hits],
                "summary": summary.to_dict(),
                "relevance_check": {
                    "status": decision["status"],
                    "checks": decision["checks"],
                }
                if decision
                else None,
            }
        except (OSError, ValueError) as error:
            st.error(f"Could not load passage search: {error}")
            return
        st.session_state["passage_search_result"] = result
        st.session_state["passage_search_request"] = request
    if st.session_state.get("passage_search_request") != request:
        return
    result = st.session_state.get("passage_search_result")
    if result is None:
        return
    st.caption(
        f"Results for: {result['query']} · {len(result['hits'])} passages shown · {method_label}"
    )
    if result["method"] != "bm25":
        st.caption(
            "These are relevance-filtered text matches, not a determination that every part of the question is answered."
        )
    with st.expander("How search ranked these passages"):
        if result["method"] != "vector":
            st.write("BM25 terms: " + ", ".join(result["query_terms"]))
        else:
            st.caption("Vector search embeds the original query without lemmatization.")
        st.caption(
            "BM25 rewards matching informative words and adjusts for repetition and passage length. Georgian mode uses an FST lemma when usable readings agree; ambiguous and unknown words keep their original forms."
        )
        st.caption(
            "Indexed fields: passage title and quotation. BM25 scores measure lexical relevance, not answer confidence or legal validity."
        )
        if result["method"] != "bm25":
            st.caption(
                "Vector search compares local text embeddings with cosine similarity. Hybrid search combines BM25 and vector ranks by reciprocal rank fusion; the raw scores are kept separate."
            )
            st.caption(
                "Nearest vectors can still be unrelated to the question. Similarity and fusion scores are not confidence estimates or a check that the corpus contains an answer."
            )
            st.write("Embedding model: " + result["encoder"]["model_id"])
            if (
                result.get("evidence_ranking")
                == "weighted_query_support_then_base_rank"
            ):
                st.caption(
                    "Accepted passages prioritize informative query support, then base rank. Displayed scores retain the original retrieval values."
                )
    if not result["hits"]:
        st.info(
            "No sufficiently relevant evidence found in this passage collection. Try a more specific query."
        )
    if result.get("relevance_check"):
        with st.expander("Relevance check"):
            st.caption(
                "A passage needs enough matching query words, or a strong cosine separated from the collection's background similarity. These calibrated signals are not answer-confidence probabilities."
            )
            st.dataframe(
                result["relevance_check"]["checks"], hide_index=True, width="stretch"
            )
    summary_view(result["summary"])
    if result["hits"]:
        st.subheader("Retrieved passages")
    for rank, hit in enumerate(result["hits"], 1):
        passage = hit["passage"]
        st.markdown(f"**{rank}. {passage['title']}** · {passage['id']}")
        st.write(passage["text"])
        st.markdown(f"[{passage['source']['title']}]({passage['source']['url']})")
        st.caption("Source type: " + passage["source"]["kind"].replace("_", " "))
        if passage["source"]["kind"] == "research":
            st.caption("Research scope · კვლევის ფარგლები: " + passage["context"])
        st.caption(" · ".join(passage["source_locations"]))
        scores = []
        if hit["bm25_score"] is not None:
            scores.append(f"BM25: {hit['bm25_score']:.3f}")
        if hit["vector_score"] is not None:
            scores.append(f"Cosine: {hit['vector_score']:.3f}")
        if result["method"] == "hybrid":
            scores.append(f"Fusion: {hit['score']:.5f}")
        st.caption(" · ".join(scores))
        if hit["matched_terms"]:
            st.caption("Matched keywords: " + ", ".join(hit["matched_terms"]))
        with st.expander(
            "Source context & limits", key=f"search_context_{passage['id']}"
        ):
            st.write(passage["context"])
            st.caption("Corpus sentences: " + ", ".join(passage["corpus_sentence_ids"]))
            st.caption(
                "Source snapshot collected: " + passage["source"]["collected_on"]
            )
    st.download_button(
        "Download search results (JSON)",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="search-results.json",
        mime="application/json",
    )
