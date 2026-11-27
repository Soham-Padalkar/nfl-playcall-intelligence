"""Read-only game tracker and outcome comparison."""

from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from playcall import ui
from playcall.gamecast import GamecastError, load_gamecast
from playcall.simulation import GameState, representative_outcome

CENTRAL = ZoneInfo("America/Chicago")


@st.cache_data(ttl=20, max_entries=4, show_spinner=False)
def _fetch(event_id, away, home):
    return load_gamecast(event_id, away, home)


def _spot_key(situation):
    return (situation.possession, situation.down, situation.distance, situation.yardline_100)


def _state(situation, period, clock, scores, game, rest, recent):
    if (
        not situation.complete
        or situation.possession != game["away"]
        or period not in range(1, 5)
        or clock is None
        or None in scores
    ):
        return None
    minutes, seconds = map(int, clock.split(":"))
    return GameState(
        offense=game["away"],
        defense=game["home"],
        down=situation.down,
        distance=situation.distance,
        yardline_100=situation.yardline_100,
        game_seconds_remaining=(4 - period) * 900 + min(900, minutes * 60 + seconds),
        score_differential=scores[0] - scores[1],
        offense_rest=rest[0],
        defense_rest=rest[1],
        previous_call=recent[-1] if recent else None,
        recent_calls=tuple(recent),
    )


def _forecast(model, state, *, detailed=False):
    prediction = model.predict(state) if detailed else model.call_probabilities(state)
    call = "pass" if prediction["p_pass"] >= 0.5 else "run"
    result = representative_outcome(model.outcome_distribution(state, call))
    options = prediction.get("setups", {}).get(call, {}).get("options", ())
    return {
        "call": call,
        "probability": prediction[f"p_{call}"],
        "result": result,
        "setup": options[0] if options else None,
        "prediction": prediction,
    }


def _observed_states(snapshot, game, rest):
    scores = (None, None)
    recent = []
    states = {}
    for play in snapshot.plays:
        if play.team == game["away"] and play.call:
            states[play.id] = _state(
                play.before, play.period, play.clock, scores, game, rest, recent
            )
            recent = [*recent, play.call][-3:]
        if None not in (play.away_score, play.home_score):
            scores = (play.away_score, play.home_score)
    return states


def _settle_pending(session, snapshot):
    pending = session.get("pending")
    if not pending:
        return
    ids = [play.id for play in snapshot.plays]
    anchor = pending["anchor"]
    if anchor is not None and anchor not in ids:
        return
    start = ids.index(anchor) + 1 if anchor is not None else 0
    for play in snapshot.plays[start:]:
        if play.call or play.scoring or play.turnover:
            if play.call and _spot_key(play.before) == pending["spot"]:
                session["recorded"].setdefault(play.id, pending["forecast"])
            session.pop("pending", None)
            return


def _current_forecast(snapshot, model, game, rest, session):
    _settle_pending(session, snapshot)
    if model is None:
        return None
    if snapshot.phase == "pregame":
        return _forecast(
            model, GameState(offense_rest=rest[0], defense_rest=rest[1]), detailed=True
        )
    if snapshot.phase != "live":
        return None
    state = _state(
        snapshot,
        snapshot.period,
        snapshot.clock,
        (snapshot.away_score, snapshot.home_score),
        game,
        rest,
        snapshot.recent_calls,
    )
    if state is None or state.game_seconds_remaining == 0:
        return None
    key = (
        _spot_key(snapshot),
        snapshot.period,
        snapshot.clock,
        state.score_differential,
        state.recent_calls,
        model.version,
    )
    saved = session.get("current")
    forecast = saved[1] if saved and saved[0] == key else _forecast(model, state, detailed=True)
    session["current"] = (key, forecast)
    anchor = snapshot.plays[-1].id if snapshot.plays else None
    pending = session.get("pending")
    if not pending or pending["anchor"] != anchor or pending["spot"] != _spot_key(snapshot):
        session["pending"] = {"anchor": anchor, "spot": _spot_key(snapshot), "forecast": forecast}
    return forecast


def _scoreboard(snapshot, game):
    score_away = snapshot.away_score if snapshot.away_score is not None else "—"
    score_home = snapshot.home_score if snapshot.home_score is not None else "—"
    timing = (
        f"Q{snapshot.period} · {snapshot.clock}"
        if snapshot.phase == "live" and snapshot.period in range(1, 5) and snapshot.clock
        else ""
    )
    if snapshot.phase == "pregame":
        kickoff = datetime.fromisoformat(snapshot.starts_at or game["kickoff_utc"]).astimezone(
            CENTRAL
        )
        timing = f"{kickoff:%a, %b %d · %I:%M %p %Z}"
    status = "Scheduled" if snapshot.phase == "pregame" else snapshot.status
    status_class = ' class="is-live"' if snapshot.phase == "live" else ""
    st.html(
        '<div class="game-score" aria-label="Actual game score">'
        f"<div><strong>{score_away}</strong><span>{escape(game['away'])}</span></div>"
        f"<div><span{status_class}>{escape(status)}</span><span>{escape(timing)}</span></div>"
        f"<div><strong>{score_home}</strong><span>{escape(game['home'])}</span></div></div>"
    )


def _field_position(snapshot):
    if not snapshot.possession or snapshot.yardline_100 is None:
        return
    atlanta_ball = snapshot.possession == snapshot.away
    position = 100 - snapshot.yardline_100 if atlanta_ball else snapshot.yardline_100
    target = position + (snapshot.distance or 0) * (1 if atlanta_ball else -1)
    target = min(100, max(0, target))
    marker = (
        f'<span class="feed-target" style="--line-to-gain:{target}%"></span>'
        if snapshot.distance
        else ""
    )
    label = f"{snapshot.possession} possession"
    if snapshot.down in range(1, 5) and snapshot.distance:
        ordinal = ("1st", "2nd", "3rd", "4th")[snapshot.down - 1]
        to_go = "goal" if snapshot.distance >= snapshot.yardline_100 else snapshot.distance
        label += f" · {ordinal} & {to_go}"
    if snapshot.spot:
        label += f" · {snapshot.spot}"
    st.html(
        f'<div class="game-field"><strong>{escape(label)}</strong>'
        f'<div class="field-position-track" aria-hidden="true">{marker}'
        f'<span class="feed-ball" style="--ball-spot:{position}%"></span></div>'
        '<div class="field-position-labels"><span>ATL goal</span><span>50</span>'
        "<span>MIN goal</span></div></div>"
    )
    st.caption("Lime marks the ball. Blue marks the line to gain.")


def _forecast_text(forecast):
    result = forecast["result"]
    gain = f" · {result['yards']:+d} yd projected" if result else ""
    return f"{forecast['call'].title()} · {forecast['probability']:.1%}{gain}"


def _recent_plays(snapshot, model, game, rest, session):
    st.subheader("Play-by-play and predictions")
    if not snapshot.plays:
        st.info("Play-by-play will appear when ESPN publishes the first play.")
        return
    plays = snapshot.plays[-12:]
    if snapshot.opening_plays:
        selection = st.segmented_control(
            "Plays to show", ["Recent plays", "Atlanta opening drive"], default="Recent plays"
        )
        if selection == "Atlanta opening drive":
            plays = snapshot.opening_plays
            if snapshot.opening_drive and snapshot.opening_drive.result:
                st.caption(f"Drive result · {snapshot.opening_drive.result}")
    states = _observed_states(snapshot, game, rest)
    recorded = session["recorded"]
    replay = session["replay"]
    rows = []
    for play in reversed(plays):
        forecast = recorded.get(play.id)
        basis = "Captured live"
        if forecast is None and model is not None and (state := states.get(play.id)) is not None:
            key = (play.id, state, model.version)
            if key not in replay:
                replay[key] = _forecast(model, state)
            forecast = replay[key]
            basis = "Pre-snap replay"
        rows.append(
            {
                "Clock": f"Q{play.period} {play.clock or ''}" if play.period else "—",
                "Ball": play.team or "—",
                "Actual play": play.text,
                "Actual yards": play.yards,
                "Model forecast": _forecast_text(forecast) if forecast else "—",
                "Forecast basis": basis if forecast else "—",
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Actual play": st.column_config.TextColumn(width="large"),
            "Model forecast": st.column_config.TextColumn(width="medium"),
        },
    )
    st.caption(
        "Captured live means forecast before ESPN reported the play in this session. "
        "Pre-snap replays use recorded down, distance, clock, score and earlier calls."
    )


@st.fragment(run_every="30s")
def game_tracker(game):
    event_id = game.get("espn_event_id")
    if not event_id:
        st.info("No game feed is configured for this matchup.")
        return
    live_key = f"espn_tracker_{event_id}"
    session = st.session_state.setdefault(live_key, {"recorded": {}, "replay": {}})
    try:
        snapshot = _fetch(event_id, game["away"], game["home"])
    except GamecastError:
        snapshot = session.get("snapshot")
        st.warning("The ESPN feed is temporarily unavailable. The tracker will retry.")
        if snapshot is None:
            return
        st.caption("Showing the last successful update.")
        stale = True
    else:
        session["snapshot"] = snapshot
        stale = False
    _scoreboard(snapshot, game)
    checked = datetime.fromisoformat(snapshot.fetched_at).astimezone(CENTRAL)
    source = f"https://www.espn.com/nfl/game/_/gameId/{event_id}"
    st.caption(
        f"Feed checked {checked:%I:%M:%S %p %Z}. Refreshes every 30 seconds. [ESPN Gamecast]({source})"
    )
    actual, prediction = st.columns(2)
    with actual:
        st.subheader("On the field")
        if snapshot.phase == "live":
            _field_position(snapshot)
        if snapshot.plays:
            play = snapshot.plays[-1]
            st.html(
                '<div class="gamecast-row"><span>Latest reported play</span>'
                f"<p>{escape(play.text)}</p></div>"
            )
        elif snapshot.phase == "pregame":
            st.info("Awaiting kickoff. The score and plays will appear here as ESPN reports them.")
        else:
            st.info("Waiting for play-by-play data from ESPN.")
        if snapshot.current_drive and snapshot.current_drive.description:
            st.caption(snapshot.current_drive.description)
    model = ui.get_model()
    rest = ui.scheduled_rest(game["game_id"]) if model is not None else (None, None)
    with prediction:
        st.subheader("Atlanta’s next play")
        forecast = None if stale else _current_forecast(snapshot, model, game, rest, session)
        if stale:
            st.info("Waiting for a fresh game state to forecast the next play.")
        elif snapshot.phase == "final":
            st.info("Final. Review the actual plays and their forecasts below.")
        elif forecast is None:
            message = "Waiting for a complete Atlanta pre-snap state from the feed."
            if model is None:
                message = "Load a trained model to see the forecast."
            elif snapshot.possession and snapshot.possession != game["away"]:
                message = (
                    "Minnesota has possession. The forecast resumes when Atlanta gets the ball."
                )
            st.info(message)
        else:
            if snapshot.phase == "pregame":
                st.caption("Pregame projection assumes Atlanta starts 1st & 10 at its own 25.")
            st.html(
                f'<div class="next-call"><strong>{escape(_forecast_text(forecast))}</strong></div>'
            )
            if forecast["setup"]:
                setup = forecast["setup"]
                st.write(
                    f"{setup['personnel']} personnel, {setup['formation']}, {setup['concept']}."
                )
            ui.show_prediction(forecast["prediction"], details=False)
    _recent_plays(snapshot, model, game, rest, session)
    st.caption(
        "Forecasts use the Atlanta opening-drive model. Later possessions are outside its evaluated scope."
    )
