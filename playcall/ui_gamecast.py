"""Read-only game tracker and outcome comparison."""

from datetime import UTC, datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from playcall import ui
from playcall.concept_accuracy import normalize_forecast_concept, score_concepts
from playcall.evaluation import frozen_opening, next_play_counts, opening_results
from playcall.gamecast import GamecastError, load_gamecast
from playcall.gamecast_forecast import forecast_for_state
from playcall.simulation import GameState

CENTRAL = ZoneInfo("America/Chicago")


@st.cache_data(ttl=8, max_entries=4, show_spinner=False)
def _fetch(event_id, away, home):
    return load_gamecast(event_id, away, home)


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


def _yard_on_field(situation, away):
    if not situation.possession or situation.yardline_100 is None:
        return None
    return 100 - situation.yardline_100 if situation.possession == away else situation.yardline_100


def _field_position(snapshot):
    recorded = next(
        (
            play
            for play in reversed(snapshot.plays)
            if _yard_on_field(play.before, snapshot.away) is not None
            and _yard_on_field(play.after, snapshot.away) is not None
        ),
        None,
    )
    current = snapshot
    if _yard_on_field(current, snapshot.away) is None and recorded:
        current = recorded.after
    position = _yard_on_field(current, snapshot.away)
    if position is None:
        return
    away_ball = current.possession == snapshot.away
    target = position + (current.distance or 0) * (1 if away_ball else -1)
    target = min(100, max(0, target))
    marker = (
        f'<span class="feed-target" style="--line-to-gain:{target}%"></span>'
        if current.distance
        else ""
    )
    label = f"{current.possession} possession" if current is snapshot else "Last reported spot"
    if current.down in range(1, 5) and current.distance:
        ordinal = ("1st", "2nd", "3rd", "4th")[current.down - 1]
        to_go = "goal" if current.distance >= current.yardline_100 else current.distance
        label += f" · {ordinal} & {to_go}"
    if current.spot:
        label += f" · {current.spot}"
    start = position
    if recorded and _yard_on_field(recorded.after, snapshot.away) == position:
        start = _yard_on_field(recorded.before, snapshot.away)
    st.html(
        f'<div class="game-field"><strong>{escape(label)}</strong>'
        f'<div class="field-position-track" aria-hidden="true">{marker}'
        f'<div class="feed-ball-motion" style="--from-spot:{start}%;--ball-spot:{position}%">'
        '<span class="feed-ball"></span></div></div>'
        f'<div class="field-position-labels"><span>{escape(snapshot.away)} goal</span>'
        f"<span>50</span><span>{escape(snapshot.home)} goal</span></div></div>"
    )
    st.caption("Ball movement follows ESPN’s reported spots. Blue marks the line to gain.")


def _forecast_text(forecast):
    result = forecast["result"]
    gain = f" · {result['yards']:+d} yd projected" if result else ""
    return f"{forecast['call'].title()} · {forecast['probability']:.1%}{gain}"


def _concept(forecast):
    return normalize_forecast_concept((forecast.get("setup") or {}).get("concept"))


def _recent_plays(snapshot, ledger):
    if not snapshot.plays:
        st.info("Play-by-play will appear when ESPN publishes the first play.")
        return
    rows = []
    matched = ledger.get("matched", {})
    excluded = ledger.get("excluded", {})
    invalidated = ledger.get("invalidated", {})
    for play in reversed(snapshot.plays[-12:]):
        scored = play.id in matched and bool(play.call)
        entry = {}
        if play.team != snapshot.away:
            status = "Other offense"
        elif not play.call:
            status = "Outside run/pass scope"
        elif scored:
            entry = matched[play.id]
            status = "Scored"
        elif play.id in excluded:
            entry = excluded[play.id]
            status = (
                "Late · unscored"
                if entry.get("exclusion_reason") == "capture_at_or_after_play"
                else "Timing unverified · unscored"
            )
        elif play.id in invalidated:
            entry = invalidated[play.id]
            status = "ESPN revised play · unscored"
        else:
            status = "No saved forecast"
        forecast = entry.get("forecast")
        setup = (forecast.get("setup") or {}) if forecast else {}
        concept = setup.get("concept")
        rows.append(
            {
                "Clock": f"Q{play.period} {play.clock or ''}" if play.period else "—",
                "Ball": play.team or "—",
                "Actual play": play.text,
                "Actual yards": play.yards,
                "Forecast status": status,
                "Model forecast": _forecast_text(forecast) if forecast else "—",
                "Run/pass": ("Correct" if forecast["call"] == play.call else "Miss")
                if scored and forecast
                else "—",
                "Predicted concept": concept if concept and concept != "Unavailable" else "—",
                "Observed concept": play.concept or "—",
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
        "Saved attempts are shown for context. Only rows marked Scored contribute to run/pass "
        "accuracy. Concept accuracy also requires a comparable observed concept."
    )


def _ledger(event_id):
    from playcall.live_recorder import load_live_record

    try:
        return load_live_record(event_id)
    except (OSError, ValueError):
        st.warning("The forecast recording could not be read.")
        return {}


def _next_accuracy(plays, matched, grading, game):
    away = game.get("away_name", "Atlanta")
    correct, scored, eligible = next_play_counts(
        [(play["id"], play["call"]) for play in plays], matched
    )
    concepts_observed = [play.get("concept") for play in plays]
    if game["away"] == "CAR":
        concepts_observed = [
            concept if concept != "Screen pass" else None for concept in concepts_observed
        ]
    concepts = score_concepts(
        [_concept(matched.get(play["id"], {}).get("forecast") or {}) for play in plays],
        concepts_observed,
    )
    run_pass, concept = st.columns(2)
    with run_pass:
        st.metric("Run/pass accuracy", f"{correct / scored:.1%}" if scored else "—")
        st.caption(f"{correct}/{scored} correct · {scored}/{eligible} {away} snaps scored")
    with concept:
        accuracy = concepts["accuracy"]
        st.metric("Concept accuracy", f"{accuracy:.1%}" if accuracy is not None else "—")
        st.caption(
            f"{concepts['correct']}/{concepts['scored']} correct · "
            f"{concepts['scored']}/{eligible} {away} snaps scored"
        )
    st.caption(grading)
    st.caption(
        "Concepts use observable play descriptions, such as left run or deep pass right. "
        "Each score requires a forecast saved before ESPN’s play timestamp."
    )


@st.fragment(run_every="10s")
def game_tracker(game):
    from playcall.live_recorder import pending_for_snapshot

    event_id = game.get("espn_event_id")
    if not event_id:
        st.info("No game feed is configured for this matchup.")
        return
    away = game.get("away_name", "Atlanta")
    home = game.get("home_name", "Minnesota")
    ledger = _ledger(event_id)
    matched = ledger.get("matched", {})
    live_key = f"espn_tracker_{event_id}"
    session = st.session_state.setdefault(live_key, {})
    try:
        snapshot = _fetch(event_id, game["away"], game["home"])
    except GamecastError:
        snapshot = session.get("snapshot")
        st.warning("The ESPN feed is temporarily unavailable. The tracker will retry.")
        if ledger.get("status") == "final" and "final_play_calls" in ledger:
            score = ledger["final_score"]
            if score["away"] is not None and score["home"] is not None:
                st.write(
                    f"Final score · {game['away']} {score['away']} · {game['home']} {score['home']}"
                )
            plays = [play for play in ledger["final_play_calls"] if play["team"] == game["away"]]
            _next_accuracy(plays, matched, "Saved final ESPN results.", game)
            return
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
        f"Feed checked {checked:%I:%M:%S %p %Z}. Refreshes every 10 seconds. [ESPN Gamecast]({source})"
    )
    if snapshot.phase == "live":
        last_poll = ledger.get("last_poll_at")
        if not last_poll or datetime.now(UTC) - datetime.fromisoformat(last_poll) > timedelta(
            seconds=75
        ):
            st.warning("The scoreboard is updating. The forecast recorder has no recent poll.")
    actual, prediction = st.columns(2)
    with actual:
        st.subheader("On the field")
        if snapshot.phase in {"live", "final"}:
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
    with prediction:
        st.subheader("Predicted next play")
        pending = (
            pending_for_snapshot(ledger, snapshot)
            if ledger and not stale and snapshot.phase == "live"
            else None
        )
        forecast = pending["forecast"] if pending else None
        if not stale and snapshot.phase == "pregame" and (model := ui.get_model()):
            away_rest, home_rest = ui.scheduled_rest(game["game_id"])
            forecast = forecast_for_state(
                model,
                GameState(
                    offense=game["away"],
                    defense=game["home"],
                    offense_rest=away_rest,
                    defense_rest=home_rest,
                ),
                detailed=True,
            )
        if stale:
            st.info("Waiting for a fresh game state to forecast the next play.")
        elif snapshot.phase == "final":
            st.info("Final. Review the actual plays and their forecasts below.")
        elif forecast is None:
            message = f"Waiting for a complete {away} pre-snap state from the feed."
            if snapshot.possession and snapshot.possession != game["away"]:
                message = f"{home} has possession. The forecast resumes when {away} gets the ball."
            elif ledger.get("status") in {None, "idle", "timeout", "feed_unavailable"}:
                message = "The forecast recorder is waiting for a usable update."
            st.info(message)
        else:
            if snapshot.phase == "pregame":
                st.caption(f"Pregame projection assumes {away} starts 1st & 10 at its own 25.")
            st.html(
                f'<div class="next-call"><strong>{escape(_forecast_text(forecast))}</strong></div>'
            )
            if forecast.get("setup"):
                setup = forecast["setup"]
                details = [setup.get(field) for field in ("personnel", "formation", "concept")]
                details = [value for value in details if value and value != "Unavailable"]
                if details:
                    st.write(" · ".join(details))
        plays = [
            {"id": play.id, "call": play.call, "concept": play.concept}
            for play in snapshot.plays
            if play.team == snapshot.away and play.call
        ]
        grading = "Provisional until the game is final."
        if snapshot.phase == "final":
            grading = (
                "Final game feed and recorded matches."
                if ledger.get("status") == "final"
                else "ESPN is final. The recorder has yet to confirm its final results."
            )
        _next_accuracy(plays, matched, grading, game)
        if ledger.get("excluded"):
            st.caption(f"{len(ledger['excluded'])} forecast attempts excluded from scoring.")
        if game["away"] == "ATL":
            st.caption(
                "Forecasts after Atlanta’s opening drive are outside the model’s evaluated scope."
            )
    with st.expander("Play-by-play and predictions"):
        _recent_plays(snapshot, ledger)


@st.fragment(run_every="10s")
def opening_accuracy(game, root):
    if not game.get("espn_event_id"):
        return
    record = frozen_opening(root, game)
    if record is None:
        st.metric(
            "Opening-drive accuracy", "—", help="No pregame baseline was frozen for this game."
        )
        return
    script = record["opening_script"]
    event_id = game["espn_event_id"]
    snapshot_key = f"opening_feed_{event_id}"
    try:
        snapshot = _fetch(event_id, game["away"], game["home"])
    except GamecastError:
        ledger = _ledger(event_id)
        snapshot = st.session_state.get(snapshot_key)
        if ledger.get("status") == "final" and "final_opening_calls" in ledger:
            calls = ledger["final_opening_calls"]
            final = True
            st.caption("Showing saved final ESPN results.")
        elif snapshot is None:
            st.metric("Opening-drive accuracy", "—", help="Waiting for the ESPN feed.")
            return
        else:
            calls = [play.call for play in snapshot.opening_plays]
            final = snapshot.phase == "final"
            st.caption("Showing the last successful ESPN update.")
    else:
        st.session_state[snapshot_key] = snapshot
        calls = [play.call for play in snapshot.opening_plays]
        final = snapshot.phase == "final"
    rows = opening_results(script, calls)
    correct = sum(row["Result"] == "Correct" for row in rows)
    st.metric("Opening-drive accuracy", f"{correct / len(rows):.1%}" if rows else "—")
    st.caption(
        f"{correct} correct out of {len(rows)} reported "
        f"{game.get('away_name', 'Atlanta')} opening-drive runs and passes. "
        "Calls are matched in snap order. Unforecasted snaps remain in the denominator. "
        + ("Final game feed." if final else "Provisional until the game is final.")
    )
    with st.expander("Frozen opening script vs. actual"):
        st.caption(f"Frozen {record['created_at']} · {len(script)} projected snaps")
        st.dataframe(
            rows
            or [
                {
                    "Snap": index,
                    "Frozen call": play["call"],
                    "Actual call": "—",
                    "Result": "Pending",
                }
                for index, play in enumerate(script, 1)
            ],
            hide_index=True,
            width="stretch",
        )
