"""Reviewable checker suggestions; keep the original unless an edit is selected."""

import hashlib
import json

import streamlit as st

from ufleba_lens.spelling.catalog import rule_catalog
from ufleba_lens.spelling.models import ClauseLink, ModifierLink, apply_edits
from ufleba_lens.spelling.rules import RULE_BY_ID
from ufleba_lens.text import tokenize


def spelling_view(get_checker):
    with st.expander("Supported grammar rules · გრამატიკული წესები"):
        st.caption(
            "Each row is an executable check variant. Automatic detection is conservative; examples do not imply unrestricted coverage."
        )
        st.dataframe(rule_catalog(), hide_index=True, width="stretch")
    with st.form("spelling"):
        text = st.text_area(
            "Text to check", value="ჩვენ მივიღე დაზიანებულლი ნივთი.", max_chars=3000
        )
        with st.expander("Known grammar links (optional)"):
            st.caption(
                "For simple active class-1 transitive clauses only. Local adjective phrases and reviewed animate-actor/goods clauses are detected automatically. Supply links for other supported cases. Roles are never guessed from word order. Leave 0 for automatic checks only. Token numbers include punctuation."
            )
            st.code(
                " · ".join(f"{i}: {t.form}" for i, t in enumerate(tokenize(text), 1))
            )
            predicate = st.number_input(
                "Predicate token (0 = none)", min_value=0, value=0, step=1
            )
            subject = st.number_input(
                "Subject token (0 = omitted)", min_value=0, value=0, step=1
            )
            direct_object = st.number_input(
                "Direct object token (0 = omitted)", min_value=0, value=0, step=1
            )
            modifier = st.number_input(
                "Adjective modifier token (0 = none)", min_value=0, value=0, step=1
            )
            head = st.number_input(
                "Modifier's head token (0 = none)", min_value=0, value=0, step=1
            )
        submitted = st.form_submit_button("Check text")
    if submitted:
        st.session_state.pop("spelling_result", None)
        if not text.strip():
            st.info("Enter a Georgian word or sentence to check.")
            return
        try:
            if (subject or direct_object) and not predicate:
                raise ValueError("Supply the predicate token for a clause link.")
            if bool(modifier) != bool(head):
                raise ValueError("Supply both the adjective modifier and its head.")
            clauses = (
                [
                    ClauseLink(
                        predicate - 1,
                        subject - 1 if subject else None,
                        direct_object - 1 if direct_object else None,
                    )
                ]
                if predicate
                else []
            )
            modifiers = [ModifierLink(modifier - 1, head - 1)] if modifier else []
            result = get_checker().check(
                text, clause_links=clauses, modifier_links=modifiers
            )
        except (OSError, ValueError, TypeError) as error:
            st.error(str(error))
            return
        st.session_state["spelling_result"] = result.to_dict()
    result = st.session_state.get("spelling_result")
    if result is None:
        return
    st.caption(
        "Spelling proposals prefer smaller edit distances, then n-gram context. Grammar proposals use supported rules and inflections. Unknown names/terms can be valid; your source text stays unchanged until you select edits."
    )
    if not result["issues"]:
        st.success(
            "No supported issue found. This does not certify the entire sentence's grammar."
        )
    chosen = []
    signature = hashlib.sha256(result["text"].encode()).hexdigest()[:12]
    for i, issue in enumerate(result["issues"]):
        st.write(f"**{issue['original']}** — {issue['message']}")
        options = ["Keep original", *(s["replacement"] for s in issue["suggestions"])]
        choice = st.selectbox(
            "Correction for " + issue["original"],
            options,
            key=f"spelling_choice_{signature}_{i}",
        )
        if choice != "Keep original":
            chosen.append((issue["start"], issue["end"], issue["original"], choice))
        with st.expander("Suggestion evidence", expanded=False):
            for rule_id in (issue["rule_id"], *issue.get("related_rules", [])):
                rule = RULE_BY_ID.get(rule_id)
                if rule:
                    st.caption(f"{rule.id}: {rule.description}")
                    st.markdown(f"[Grammar reference]({rule.reference})")
            if issue["suggestions"]:
                st.dataframe(issue["suggestions"], hide_index=True, width="stretch")
    if st.button("Preview selected corrections"):
        try:
            st.code(apply_edits(result["text"], chosen))
        except ValueError as error:
            st.error(str(error))
    st.download_button(
        "Download checker report",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="spelling-report.json",
        mime="application/json",
    )
