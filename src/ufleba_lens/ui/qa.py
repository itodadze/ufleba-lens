"""Questions, statement verification and inspectable source evidence."""

import json

import streamlit as st

from ufleba_lens.qa.facts import RELATIONS
from ufleba_lens.retrieval.tokenizer import SearchTokenizer

_QUESTION = "სჭირდება თუ არა მაღაზიას ჩემი თანხმობა პირდაპირი მარკეტინგისთვის და შეიძლება მისი გამოხმობისთვის საფასური მომთხოვოს?"
_STATEMENT = "პირდაპირი მარკეტინგისთვის თანხმობა აუცილებელია და მარკეტინგის თანხმობის გამოხმობა ფასიანია."
_EXAMPLES = {
    "Marketing consent": _QUESTION,
    "Defective goods: what can I request?": "რა შემიძლია მოვთხოვო მოვაჭრეს ნაკლიანი ნივთის მიღებისას?",
    "Explain a commercial guarantee": "რა არის კომერციული გარანტია?",
    "Compare material and legal defects": "რას ნიშნავს უფლებრივი ნაკლი და რით განსხვავდება ნივთობრივისგან?",
    "Research: online shipping costs": "რატომ უჯდებათ ონლაინ გამყიდველებს საქონლის ტრანსპორტირება უფრო ძვირი?",
    "Four-premise consent inference": "პირდაპირი მარკეტინგისთვის თანხმობა აუცილებელია და შემიძლია მისი იმავე ფორმით უფასოდ გამოხმობა?",
    "Commercial guarantee inference": "არის კომერციული გარანტია დამატებითი დაცვა; ანაცვლებს კომერციული გარანტია კანონისმიერს; რამდენია კანონისმიერი გარანტიის ხანგრძლივობა?",
    "Two different proof burdens": "ვინ ამტკიცებს ხელშეკრულებაზე უარის თქმის უფლების განხორციელებას და ვინ ამტკიცებს ინფორმაციის მიწოდების მოთხოვნების შესრულებას?",
    "Delivery risk conditions": "როდის გადადის რისკი მომხმარებლისთვის საქონლის გადაცემისას და როდის გადადის რისკი მომხმარებლის დავალებით გადამზიდავის მიერ გაგზავნისას?",
    "Separate agency clocks": "რამდენია სააგენტოს საქმის შესწავლის საწყისი ვადა; რამდენია სააგენტოს საქმის შესწავლის გაგრძელების ზღვარი; რა ვადაში გასაჩივრდება სააგენტოს გადაწყვეტილება?",
}


def _select_example():
    st.session_state["qa_question"] = _EXAMPLES[st.session_state["qa_example"]]


def _evidence_view(result):
    grouped = {}
    for hop in result["hops"]:
        if hop["status"] not in {"resolved", "partial_evidence"}:
            continue
        for fact in hop["facts"]:
            identifier = fact["passage"]["id"]
            group = grouped.setdefault(
                identifier, {"passage": fact["passage"], "quotes": []}
            )
            if fact["quote"] not in group["quotes"]:
                group["quotes"].append(fact["quote"])
    if not grouped:
        return
    with st.expander("QA evidence & source context"):
        for identifier, group in grouped.items():
            passage = group["passage"]
            st.markdown(
                f"**{identifier}** · [{passage['source']['title']}]({passage['source']['url']})"
            )
            for quote in group["quotes"]:
                st.write(quote)
            st.caption(" · ".join(passage["source_locations"]))
            st.write(passage["context"])
            st.caption(
                "Source snapshot collected: " + passage["source"]["collected_on"]
            )


def qa_view(load_answerer, version):
    st.subheader("Questions & statement verification")
    st.caption(
        "Uses the stored source snapshot. Precise fact questions use checked extraction; broader explanations and comparisons use cited source quotations. Missing details stay unresolved."
    )
    mode = st.radio(
        "QA mode", ("Ask a question", "Verify a statement"), horizontal=True
    )
    question_mode = mode == "Ask a question"
    if question_mode:
        st.selectbox(
            "Example question",
            tuple(_EXAMPLES),
            key="qa_example",
            on_change=_select_example,
        )
    with st.form("qa_form"):
        text = st.text_area(
            "Question" if question_mode else "Statement",
            value=_QUESTION if question_mode else _STATEMENT,
            key="qa_question" if question_mode else "qa_statement",
            max_chars=1500,
        )
        if not question_mode:
            st.caption(
                "Use short statements joined by და (AND) or ან (OR). Parentheses group clauses; არა (...) negates a group. Unsupported wording returns Unknown."
            )
        submitted = st.form_submit_button(
            "Answer question" if question_mode else "Check statement"
        )
    request = (mode, text, version)
    if submitted:
        st.session_state.pop("qa_result", None)
        if not SearchTokenizer()(text):
            st.info("Enter a question or statement with useful words.")
            return
        try:
            answerer = load_answerer()
            result = answerer.answer(text) if question_mode else answerer.verify(text)
        except (OSError, ValueError) as error:
            st.error(f"Could not prepare QA evidence: {error}")
            return
        st.session_state["qa_result"] = result
        st.session_state["qa_request"] = request
    if st.session_state.get("qa_request") != request:
        return
    result = st.session_state.get("qa_result")
    if result is None:
        return
    st.caption("Result for: " + result["text"])
    if question_mode:
        status = result["status"]
        if status == "answered":
            st.success(
                "Source-based response from retrieved quotations."
                if result.get("answer_kind") == "extractive"
                else "Answered from stored evidence."
            )
        elif status == "partial":
            st.warning("Partial answer: some requested information remains unresolved.")
        elif status == "unsupported":
            st.info("This topic or wording is outside the supported question patterns.")
        else:
            st.info("The retrieved quotations do not establish the requested answer.")
        for part in result["parts"]:
            if part["status"] in {"resolved", "partial_evidence"}:
                if part.get("answer_kind") == "extractive":
                    st.caption("Quoted source response · წყაროს უცვლელი ამონარიდი")
                st.write(part["answer"])
                st.caption(
                    "Evidence: "
                    + ", ".join(
                        dict.fromkeys(e["passage"]["id"] for e in part["evidence"])
                    )
                )
                if part.get("answer_kind") == "extractive":
                    for e in part["evidence"]:
                        if e["passage"]["source"]["kind"] == "research":
                            st.caption(
                                "Research scope · კვლევის ფარგლები: "
                                + e["passage"]["context"]
                            )
                    st.caption(part["reason"])
            else:
                label = (
                    RELATIONS[part["relation"]].label
                    if part["relation"]
                    else part["request"]
                )
                st.write("Unresolved: " + label)
                if part.get("reason"):
                    st.caption(part["reason"])
        if result["composition"]:
            composition = result["composition"]
            st.write("Evidence combination · მტკიცებულებების გაერთიანება")
            st.caption(
                "Type: " + composition.get("kind", "scoped_inference").replace("_", " ")
            )
            for number, step in enumerate(composition.get("steps", ()), 1):
                st.write(f"{number}. {step['answer']}")
                st.caption("Premise evidence: " + ", ".join(step["passage_ids"]))
            st.write(result["composition"]["conclusion"])
            st.caption(
                "Combined evidence: " + ", ".join(result["evidence_passage_ids"])
            )
    else:
        truth = result["truth"]
        if truth == "supported":
            st.success("Supported by the stored evidence.")
        elif truth == "contradicted":
            st.warning("Contradicted by the stored evidence.")
        else:
            st.info(
                "Unknown: the statement is unsupported, ambiguous, or lacks quoted evidence."
            )
        if result.get("reason"):
            st.caption(result["reason"])
    _evidence_view(result)
    if question_mode and result.get("question_analysis"):
        with st.expander("Question interpretation"):
            st.caption("Requested answer type: " + result["question_analysis"]["field"])
            st.write(
                "Matching concepts: "
                + ", ".join(
                    c.replace("_", " ") for c in result["question_analysis"]["concepts"]
                )
            )
    with st.expander("QA evidence steps"):
        st.json(
            [
                {
                    **{k: v for k, v in h.items() if k != "facts"},
                    "supporting_passages": sorted(
                        {f["passage"]["id"] for f in h["facts"]}
                    ),
                }
                for h in result["hops"]
            ]
        )
        if not question_mode and result.get("tree"):
            st.json(result["tree"], expanded=False)
    st.download_button(
        "Download QA result (JSON)",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="qa-result.json",
        mime="application/json",
    )
