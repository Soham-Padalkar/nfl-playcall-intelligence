"""Run with streamlit run app.py."""

from html import escape

import streamlit as st

from playcall import ui, ui_forecast

PAGES = {
    "Opening-Drive Predictor": ui_forecast.predictor,
    "Live Prediction & Evaluation": ui_forecast.live,
}

st.set_page_config(page_title="NFL Playcall Intelligence", layout="wide")
ui.style()
game = ui.context()["game"]
with st.sidebar:
    st.html(
        '<div class="sidebar-brand"><strong>NFL Playcall<br>Intelligence</strong>'
        f"<span>{escape(game.get('away_name', 'Atlanta'))} at "
        f"{escape(game.get('home_name', 'Minnesota'))}</span></div>"
    )
    page = st.radio(
        "Dashboard pages",
        list(PAGES),
        key="dashboard_page",
        label_visibility="collapsed",
        bind="query-params",
    )
    st.divider()
    st.caption("ESPN play-by-play and model forecasts")

ui.matchup_masthead()
st.title(page)
PAGES[page]()
