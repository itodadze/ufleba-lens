"""Compose the Streamlit demo tabs; resources and views live in their modules."""

import streamlit as st

from ufleba_lens.paths import PROJECT_ROOT
from ufleba_lens.ui import resources
from ufleba_lens.ui.fol import fol_view
from ufleba_lens.ui.morphology import analysis_view, generation_view
from ufleba_lens.ui.qa import qa_view
from ufleba_lens.ui.retrieval import search_view
from ufleba_lens.ui.semantics import semantics_view
from ufleba_lens.ui.spelling import spelling_view
from ufleba_lens.ui.translation import translation_view


def main():
    st.set_page_config(page_title="Ufleba Lens", layout="wide")
    st.title("Ufleba Lens")
    st.caption("ქართული ენის დამუშავება · Georgian NLP")
    analysis, generation, spelling, meaning, search, qa, fol, translation = st.tabs(
        [
            "Analyze text",
            "Generate word forms",
            "Check spelling & grammar",
            "Sentence meaning",
            "Search passages",
            "Questions & verification",
            "Logic formulas",
            "Text translation",
        ]
    )
    with analysis:
        analysis_view(resources.get_analyzer)
    with generation:
        generation_view(resources.get_analyzer)
    with spelling:
        spelling_view(resources.get_checker)
    with meaning:
        semantics_view(PROJECT_ROOT, resources.get_analyzer)
    with search:
        search_view(resources.get_search, resources.search_version(PROJECT_ROOT))
    with qa:
        qa_view(resources.get_answerer, resources.qa_version(PROJECT_ROOT))
    with fol:
        fol_view(PROJECT_ROOT, resources.fol_version(PROJECT_ROOT))
    with translation:
        translation_view(
            PROJECT_ROOT,
            resources.translation_version(PROJECT_ROOT),
            resources.get_translator,
        )
