"""Streamlit entry point and sidebar navigation."""

import streamlit as st

from web_stats.analysis import run_analysis
from web_stats.merge_page import run_merge

st.set_page_config(page_title="Web Stats", layout="wide")
page = st.navigation(
    [
        st.Page(
            run_analysis,
            title="Analysis",
            url_path="analysis",
            default=True,
        ),
        st.Page(
            run_merge,
            title="Merge HILIC + RP",
            url_path="merge",
        ),
    ],
    position="sidebar",
)
page.run()
