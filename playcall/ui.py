"""Shared dashboard data access and chart styling."""

from html import escape
from pathlib import Path
from pickle import UnpicklingError

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from playcall.data import DataStore
from playcall.matchups import active_context, load_matchup_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / "models" / "playcall.joblib"
REPORT = ROOT / "models" / "backtest.json"
RUN = "#c8f573"
PASS = "#a5cbe8"
TEXT = "#eef3f6"
GRAY = "#b2c0cb"
PAPER = "#101721"
SURFACE = "#17212d"
RULE = "#425360"


def style():
    st.html(
        '<span class="dashboard-theme" hidden></span>'
        '<style>@import url("./app/static/dashboard.css");</style>'
    )


def matchup_masthead():
    game = context()["game"]
    logo = "https://a.espncdn.com/i/teamlogos/nfl/500-dark"
    away = escape(game.get("away_name", "Atlanta"))
    home = escape(game.get("home_name", "Minnesota"))
    away_logo = escape(game.get("away", "ATL").lower())
    home_logo = escape(game.get("home", "MIN").lower())
    away_mascot = escape(game.get("away_mascot", "Falcons"))
    home_mascot = escape(game.get("home_mascot", "Vikings"))
    st.html(
        f'<header class="matchup-mast" aria-label="{away} {away_mascot} at {home} {home_mascot}">'
        '<div class="mast-team">'
        f'<img src="{logo}/{away_logo}.png" alt="">'
        f"<div><span>{away}</span><strong>{away_mascot}</strong></div></div>"
        f'<div class="mast-venue"><span>Week {game.get("week", 12)}</span>'
        f"<span>{escape(game.get('stadium', 'U.S. Bank Stadium'))}</span></div>"
        f'<div class="mast-team mast-home"><div><span>{home}</span><strong>{home_mascot}</strong></div>'
        f'<img src="{logo}/{home_logo}.png" alt=""></div></header>'
    )


def context():
    return active_context()


def get_manifest():
    return DataStore(DATA).manifest()


@st.cache_data(show_spinner=False, max_entries=4)
def _target_schedule(root, dataset_version, game_id):
    schedules = DataStore(root).schedules()
    if schedules.empty:
        return {}
    match = schedules.loc[schedules["game_id"].eq(game_id)]
    return match.iloc[0].to_dict() if not match.empty else {}


def target_schedule(game_id):
    return _target_schedule(DATA, get_manifest()["dataset_version"], game_id)


def scheduled_rest(game_id):
    game = target_schedule(game_id)
    days = (game.get("away_rest"), game.get("home_rest"))
    return tuple(int(value) if pd.notna(value) and 0 <= value <= 24 else None for value in days)


@st.cache_data(show_spinner="Reading cached plays…", max_entries=2)
def _plays(root, dataset_version):
    return DataStore(root).plays()


def get_plays():
    return _plays(DATA, get_manifest()["dataset_version"])


@st.cache_resource(show_spinner="Loading the playcall model…", max_entries=2)
def _model(game, path, signature, neural_signature):
    return load_matchup_model(game, path)


def get_model():
    game = context()["game"]
    carolina = game.get("away") == "CAR"
    path = MODEL.with_name("panthers.joblib") if carolina else MODEL
    if path.is_file():
        try:
            neural = path.with_name("neural-winner.json")
            return _model(
                game,
                path,
                path.stat().st_mtime_ns,
                neural.stat().st_mtime_ns if not carolina and neural.is_file() else None,
            )
        except (
            AttributeError,
            EOFError,
            ImportError,
            OSError,
            TypeError,
            UnpicklingError,
            ValueError,
        ) as error:
            st.warning(
                f"The local model checkpoint could not be loaded. Train the model again. {error}"
            )
    return None


def require_model():
    model = get_model()
    if model is None:
        st.info(
            "Train a model from the local datasets to enable this page. See the README for the training command."
        )
    return model


def figure(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=PAPER,
        plot_bgcolor=SURFACE,
        font=dict(color=TEXT, family="Geologica, system-ui, sans-serif"),
        margin=dict(l=16, r=16, b=20, t=40),
        legend=dict(orientation="h", y=1.10),
    )
    fig.update_xaxes(gridcolor=RULE)
    fig.update_yaxes(gridcolor=RULE)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def reliability(rows, name="Model"):
    """Rows contain the forecast mean, observed pass share and bin count."""
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Perfect calibration",
        line=dict(color=GRAY, dash="dot"),
    )
    if len(rows):
        frame = pd.DataFrame(rows)
        fig.add_scatter(
            x=frame["forecast"],
            y=frame["observed"],
            customdata=frame["n"],
            mode="markers",
            name=name,
            marker=dict(color=RUN, size=11),
            hovertemplate="Forecast %{x:.1%}<br>Observed %{y:.1%}<br>%{customdata} plays<extra></extra>",
        )
    fig.update_xaxes(title="Mean predicted pass probability", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Observed pass share", tickformat=".0%", range=[0, 1])
    figure(fig)


def show_prediction(prediction, *, compact=False, details=True):
    cols = st.columns(2)
    for column, call in zip(cols, ("run", "pass"), strict=True):
        value = f"{prediction[f'p_{call}']:.1%}"
        tenths = int(value.replace(".", "").removesuffix("%"))
        column.metric(f"{call.title()} probability", value)
        column.html(
            f'<span class="forecast-count-target" data-forecast="{tenths}" hidden></span>'
            f'<style>[data-testid="stColumn"]:has(> div > div .forecast-count-target[data-forecast="{tenths}"]) '
            f"{{ --percent-target: {tenths}; }}</style>"
        )
    run_share = round(prediction["p_run"] * 100, 2)
    st.html(
        f'<div class="probability-strip" aria-hidden="true" style="--run-share:{run_share}%">'
        "<span></span><span></span></div>"
    )
    if prediction.get("selected_model"):
        st.caption(f"Selected model · {prediction['selected_model']}")
    if not details:
        return
    setups = prediction.get("setups", {})
    if any(result["options"] for result in setups.values()):
        options = [
            (option["weighted_share"], call, option)
            for call, result in setups.items()
            for option in result["options"]
        ]
        _, call, best = max(options, key=lambda item: item[0])
        carolina = context()["game"].get("away") == "CAR"
        st.markdown(f"**Projected {'concept' if carolina else 'setup'} · {call.title()}**")
        setup_cols = [st.container() for _ in range(3)] if compact else st.columns(3)
        for column, label, field in zip(
            setup_cols,
            ("Personnel", "Formation", "Play concept family"),
            ("personnel", "formation", "concept"),
            strict=True,
        ):
            column.markdown(f"**{label}**  \n{best[field]}")
        with st.expander("Other possible concepts" if carolina else "Other possible setups"):
            st.dataframe(
                [
                    {
                        "Call": family.title(),
                        **(
                            {}
                            if carolina
                            else {
                                "Personnel": option["personnel"],
                                "Formation": option["formation"],
                            }
                        ),
                        "Concept family": option["concept"],
                        "Share within run/pass": option["conditional_share"],
                        "Matching plays": option["samples"],
                    }
                    for family, result in setups.items()
                    for option in result["options"]
                ],
                hide_index=True,
                column_config={
                    "Share within run/pass": st.column_config.NumberColumn(format="percent")
                },
            )
            st.caption(
                "The model estimates these concept probabilities from historical play-by-play."
                if carolina
                else "Shares use historical plays with all three labels. The reference weighs "
                "Atlanta, recent seasons and similar situations more heavily."
            )
    uncertainty = prediction.get("uncertainty", {})
    interval = uncertainty.get("wilson95")
    if interval:
        st.caption(
            f"Historical reference · {uncertainty['n']:,} plays, {uncertainty['basis']} · "
            f"95% interval for observed pass share {interval[0]:.1%}–{interval[1]:.1%}"
        )
    tactical = prediction.get("tactical", {})
    if tactical:
        with st.expander("Tactical estimates from the historical reference"):
            rows = []
            for distribution in tactical.values():
                labels = distribution["probabilities"]
                estimate = max(labels, key=labels.get)
                rows.append(
                    {
                        "Attribute": distribution["label"],
                        "Most frequent": estimate,
                        "Share of labeled plays": labels[estimate],
                        "Labeled plays": distribution["n"],
                        "Label coverage": distribution["coverage"],
                    }
                )
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                column_config={
                    key: st.column_config.NumberColumn(key, format="percent")
                    for key in ("Share of labeled plays", "Label coverage")
                },
            )
            st.caption(
                "These estimates use labeled historical plays. Exact play concepts need verified film labels."
            )
    if prediction.get("components"):
        with st.expander("Ensemble components"):
            show_components(prediction)


def show_components(prediction):
    labels = {
        "A": "A · Direct Flores matchups",
        "B": "B · Comparable defenses",
        "C": "C · Recent tendencies",
    }
    rows = [
        {
            "Component": labels.get(key, key),
            "Pass estimate": item["p_pass"],
            "Effective sample": item["effective_n"],
            "Ensemble weight": item["weight"],
            "Sample basis": item.get("sample_basis"),
        }
        for key, item in prediction["components"].items()
    ]
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            key: st.column_config.NumberColumn(key, format="percent")
            for key in ("Pass estimate", "Ensemble weight")
        },
    )
    st.caption(
        "Weights apply to the ensemble estimate. The selected model may use a different method."
    )


def source_table(manifest):
    rows = [
        {
            "Source": name,
            "Status": entry.get("status"),
            "Rows": entry.get("rows"),
            "Retrieved": entry.get("retrieved_at"),
            "Address": entry.get("url"),
        }
        for name, entry in manifest["sources"].items()
    ]
    if rows:
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "Address": st.column_config.LinkColumn("Address", display_text="Open source")
            },
        )
    else:
        st.info("This installation has no source metadata yet.")
