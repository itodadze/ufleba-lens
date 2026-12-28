"""Reviewable checker suggestions; keep the original unless an edit is selected."""

import hashlib
import json

import streamlit as st

from ufleba_lens.lexicon.grammar import default_lexicon
from ufleba_lens.spelling.catalog import rule_catalog
from ufleba_lens.spelling.models import (
    ClauseLink,
    CorrectionDependencyError,
    ModifierLink,
    preview_corrections,
)
from ufleba_lens.spelling.rules import RULE_BY_ID
from ufleba_lens.text import tokenize


def spelling_view(get_checker):
    with st.expander("Supported grammar rules · გრამატიკული წესები"):
        st.caption(
            "Each row is an executable check variant. Automatic detection is conservative; examples do not imply unrestricted coverage."
        )
        st.dataframe(rule_catalog(), hide_index=True, width="stretch")
        with st.expander("Verb-frame evidence"):
            st.caption(
                "Project reviews are explicit lexical annotations, not independent expert validation. Unknown valency is preserved. Matching a morphology lexeme validates identity, not its argument structure."
            )
            st.dataframe(
                [
                    {
                        "Verb lemma": f.lemma,
                        "Citation": f.source_citation,
                        "Property": e.supports.replace("_", " "),
                        "Verb class": f.verb_class,
                        "Recipient valency": "Unknown"
                        if f.indirect_object is None
                        else "Possible"
                        if f.indirect_object
                        else "Reviewed two-argument frame",
                        "Review": e.method.replace("_", " "),
                        "Source": e.source,
                        "Location": e.location,
                        "Qualification": e.note,
                    }
                    for f in default_lexicon().verb_frames
                    for e in f.evidence
                ],
                hide_index=True,
                width="stretch",
            )
    with st.container():
        text = st.text_area(
            "Text to check", value="ჩვენ მივიღე დაზიანებულლი ნივთი.", max_chars=3000
        )
        with st.expander("Known grammar links (optional)"):
            st.caption(
                "For simple active class-1 transitive clauses only. Automatic links use case, agreement and reviewed verb frames. Noun identities never select roles; competing interpretations abstain. Supply links when you know the roles. Leave 0 for automatic checks only. Token numbers include punctuation."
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
        submitted = st.button("Check text")
    request = (text, predicate, subject, direct_object, modifier, head)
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
        st.session_state["spelling_request"] = request
    result = st.session_state.get("spelling_result")
    if result is None:
        return
    if st.session_state.get("spelling_request") != request:
        st.info(
            "The text or supplied links changed. Check text again to refresh the suggestions."
        )
        return
    st.caption(
        "Spelling proposals prefer smaller edit distances, then n-gram context. Grammar proposals use supported rules and inflections. Unknown names/terms can be valid; your source text stays unchanged until you select edits."
    )
    if not result["issues"]:
        if result.get("diagnostics"):
            st.info(
                "No correction proposed. Some grammar checks abstained; see the coverage details below."
            )
        else:
            st.success(
                "No issue found by the supported checks. This does not certify the entire sentence's grammar."
            )
    if result.get("diagnostics"):
        with st.expander(
            "Grammar coverage & abstentions", expanded=not bool(result["issues"])
        ):
            st.caption(
                "These explain checks that could not decide; they are not additional errors."
            )
            st.dataframe(
                [
                    {
                        "Text": result["text"][d["start"] : d["end"]],
                        "Check": d["check"],
                        "Reason": d["message"],
                        "Code": d["code"],
                    }
                    for d in result["diagnostics"]
                ],
                hide_index=True,
                width="stretch",
            )
    with st.expander("Checked text"):
        st.caption("Suggestions and preview apply to this checked source.")
        st.code(result["text"])
    chosen = []
    signature = hashlib.sha256(
        json.dumps(result, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:12]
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
        for dependency in issue.get("dependencies", ()):
            st.caption(
                "Requires: "
                + dependency["original"]
                + " → "
                + ", ".join(dependency["replacements"])
                + ". "
                + dependency["reason"]
            )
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
            st.code(preview_corrections(result, chosen))
        except CorrectionDependencyError as error:
            st.warning(str(error))
        except ValueError as error:
            st.error(str(error))
    st.download_button(
        "Download checker report",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="spelling-report.json",
        mime="application/json",
    )
