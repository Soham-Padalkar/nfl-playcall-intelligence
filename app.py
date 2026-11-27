"""Run with streamlit run app.py."""

import streamlit as st

from playcall import ui, ui_evidence, ui_forecast, ui_tools

PAGES = {
    "Matchup Overview": ui_evidence.overview,
    "Opening-Drive Predictor": ui_forecast.predictor,
    "Live Prediction & Evaluation": ui_forecast.live,
    "Playcaller Matchup Explorer": ui_evidence.matchups,
    "Defensive Similarity Explorer": ui_evidence.similarity,
    "Historical Tendencies": ui_evidence.history,
    "Video Analyzer": ui_tools.video,
    "Model Laboratory": ui_tools.laboratory,
    "GPU & System Monitor": ui_tools.monitor,
}

st.set_page_config(page_title="NFL Playcall Intelligence", layout="wide")
ui.style()
with st.sidebar:
    st.html(
        '<div class="sidebar-brand"><strong>NFL Playcall<br>Intelligence</strong>'
        "<span>Atlanta at Minnesota</span></div>"
    )
    page = st.radio(
        "Dashboard pages",
        list(PAGES),
        key="dashboard_page",
        label_visibility="collapsed",
        bind="query-params",
    )
    st.divider()
    st.caption("Local data and forecasts")

ui.matchup_masthead()
st.title(page)
PAGES[page]()
