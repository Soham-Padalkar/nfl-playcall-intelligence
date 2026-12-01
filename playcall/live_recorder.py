"""Capture away-team forecasts and audit their timing against ESPN play timestamps.

Run ``python -m playcall.live_recorder`` independently of the dashboard. The
recorder starts polling two minutes before kickoff and stops at final status
or six hours after scheduled kickoff by default.
"""

import argparse
import json
import logging
import math
import os
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

from filelock import FileLock, Timeout

from playcall.gamecast import STATE_BREAKS, GamecastError, load_gamecast
from playcall.gamecast_forecast import forecast_for_state, state_for_situation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORD_ROOT = ROOT / "data" / "predictions" / "live"
DEFAULT_INTERVAL = 3.0
MIN_INTERVAL = 2.0
PREGAME_INTERVAL = 20.0
PREGAME_LEAD = timedelta(minutes=2)
SCHEMA_VERSION = 1
LOGGER = logging.getLogger(__name__)


def _now():
    return datetime.now(UTC)


def _record_path(event_id, root):
    event_id = str(event_id)
    if not event_id.isascii() or not event_id.isdigit():
        raise ValueError("ESPN event ID must contain only digits.")
    return Path(root) / f"{event_id}.json"


def load_live_record(event_id, *, root=DEFAULT_RECORD_ROOT):
    """Read an atomic snapshot of the recorder state for one ESPN event."""
    path = _record_path(event_id, root)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {
            "schema_version": SCHEMA_VERSION,
            "event_id": str(event_id),
            "status": "idle",
            "error": None,
            "last_poll_at": None,
            "last_source_fetched_at": None,
            "pending": None,
            "matched": {},
            "excluded": {},
            "invalidated": {},
            "observed_play_ids": [],
            "seen_play_ids": [],
            "feed_arrivals": {},
            "capture_anchor": None,
        }
    if record.get("schema_version") != SCHEMA_VERSION or record.get("event_id") != str(event_id):
        raise ValueError(f"Unsupported live recorder schema or event ID in {path}.")
    record.setdefault("excluded", {})
    record.setdefault("seen_play_ids", record["observed_play_ids"].copy())
    record.setdefault("capture_anchor", None)
    record.setdefault("feed_arrivals", {})
    for play_id, match in tuple(record["matched"].items()):
        reason = _timing_exclusion(match)
        if reason:
            record["excluded"][play_id] = {
                **record["matched"].pop(play_id),
                "exclusion_reason": reason,
            }
    return record


def _publish(path, record):
    # The previous state stays readable while the next state reaches disk.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                # Windows readers can temporarily hold the path open.
                sleep(0.05)
    finally:
        temporary.unlink(missing_ok=True)


def _field(situation):
    return [situation.possession, situation.down, situation.distance, situation.yardline_100]


def _scores(item):
    return [item.away_score, item.home_score]


def _clock_seconds(clock):
    minutes, seconds = map(int, clock.split(":"))
    return minutes * 60 + seconds


def pending_for_snapshot(record, snapshot):
    """Return the pending away-team forecast for this exact observed situation, if any."""
    pending = record["pending"]
    if (
        pending
        and record["status"] == "live"
        and snapshot.event_id == record["event_id"]
        and snapshot.phase == "live"
        and snapshot.possession == snapshot.away
        and snapshot.plays
        and snapshot.plays[-1].id == pending["anchor"]
        and snapshot.period == pending["period"]
        and _scores(snapshot) == pending["scores"]
        and _field(snapshot) == pending["field"]
    ):
        return pending
    return None


def _actual(play):
    return {
        "id": play.id,
        "drive_id": play.drive_id,
        "call": play.call,
        "kind": play.kind,
        "yards": play.yards,
        "field": _field(play.before),
        "period": play.period,
        "clock": play.clock,
        "scores": _scores(play),
        "turnover": play.turnover,
        "scoring": play.scoring,
        "penalty": play.penalty,
        "wall_clock": play.wall_clock,
        "concept": play.concept,
    }


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.utcoffset() is not None else None


def _timing_exclusion(match):
    captured = _timestamp(match.get("captured_at"))
    play_time = _timestamp(match["actual"].get("wall_clock"))
    result_poll = _timestamp(match.get("result_poll_started_at"))
    if play_time is None:
        return "missing_play_wall_clock"
    if captured is None:
        return "missing_capture_timestamp"
    if captured >= play_time:
        return "capture_at_or_after_play"
    if result_poll is None or captured >= result_poll:
        return "capture_at_or_after_result_poll"
    fetched = _timestamp(match.get("matched_at"))
    if fetched is None or play_time > fetched:
        return "play_wall_clock_after_result_fetch"
    return None


def _matches(pending, anchor, actual):
    return (
        _scores(anchor) == pending["scores"]
        and _field(anchor.after) == pending["field"]
        and actual.call in {"run", "pass"}
        and not actual.penalty
        and actual.period == pending["period"]
        and actual.clock is not None
        and _clock_seconds(actual.clock) <= _clock_seconds(pending["clock"])
        and _field(actual.before) == pending["field"]
    )


def _revise_matches(record, snapshot):
    observed = {play.id: _actual(play) for play in snapshot.plays}
    for play_id, match in tuple(record["matched"].items()):
        revised = observed.get(play_id)
        if revised is None and snapshot.phase != "final":
            continue
        original = match["actual"]
        if revised is not None:
            # Retain a timestamp observed in the result when a later response omits it.
            revised["wall_clock"] = revised["wall_clock"] or original["wall_clock"]
            if all(
                revised.get(key) == value
                for key, value in original.items()
                if key not in {"wall_clock", "concept"}
            ):
                reason = _timing_exclusion({**match, "actual": revised})
                if reason is None:
                    match["actual"] = revised
                    continue
                record["excluded"][play_id] = {
                    **record["matched"].pop(play_id),
                    "actual": revised,
                    "original_actual": original,
                    "exclusion_reason": reason,
                    "excluded_at": snapshot.fetched_at,
                }
                LOGGER.info("ESPN play %s removed from scoring (%s).", play_id, reason)
                continue
        if revised != original:
            record["invalidated"][play_id] = {
                **record["matched"].pop(play_id),
                "invalidated_at": snapshot.fetched_at,
                "revised_actual": revised,
            }
            LOGGER.info("ESPN revised or removed scored play %s.", play_id)


def _resolve_pending(record, snapshot, seen_ids, poll_started_at):
    pending = record["pending"]
    if pending is None:
        return
    ids = record["observed_play_ids"]
    anchor_id = pending["anchor"]
    if anchor_id not in ids:
        LOGGER.info("ESPN removed the pending forecast anchor %s.", anchor_id)
        record["pending"] = None
        return
    index = ids.index(anchor_id)
    if index == len(ids) - 1:
        return
    anchor, actual = snapshot.plays[index : index + 2]
    record["pending"] = None
    if actual.id in seen_ids or not _matches(pending, anchor, actual):
        LOGGER.info(
            "ESPN play %s did not follow forecast anchor %s in the recorded state.",
            actual.id,
            anchor_id,
        )
        return
    match = {
        **pending,
        "actual": _actual(actual),
        "matched_at": snapshot.fetched_at,
        "result_poll_started_at": poll_started_at.isoformat(),
    }
    reason = _timing_exclusion(match)
    if reason:
        record["excluded"][actual.id] = {**match, "exclusion_reason": reason}
        LOGGER.info("ESPN play %s excluded from scoring (%s).", actual.id, reason)
    else:
        record["matched"][actual.id] = match


def _save_final(record, snapshot):
    record.update(
        status="final",
        pending=None,
        final_score={"away": snapshot.away_score, "home": snapshot.home_score},
        final_source_fetched_at=snapshot.fetched_at,
        final_play_calls=[
            {"id": play.id, "team": play.team, "call": play.call, "concept": play.concept}
            for play in snapshot.plays
            if play.call in {"run", "pass"}
        ],
        final_opening_calls=[play.call for play in snapshot.opening_plays],
        final_opening_play_ids=[play.id for play in snapshot.opening_plays],
    )


def record_snapshot(record, snapshot, model, game, rest, poll_started_at, *, now=_now):
    """Apply one live ESPN observation to a loaded recorder record."""
    if snapshot.event_id != record["event_id"]:
        raise ValueError("ESPN snapshot event does not match the live recorder.")
    ids = [play.id for play in snapshot.plays]
    previous_ids = record["observed_play_ids"]
    record["last_poll_at"] = poll_started_at.isoformat()
    previous_fetch = record["last_source_fetched_at"]
    fetched = _timestamp(snapshot.fetched_at)
    last_fetch = _timestamp(previous_fetch)
    error = None
    if fetched is None or (last_fetch is not None and fetched < last_fetch):
        error = "ESPN snapshot timestamp was missing or regressed."
    elif len(ids) != len(set(ids)):
        error = "ESPN returned duplicate play IDs."
    elif (
        snapshot.phase != "final"
        and len(ids) < len(previous_ids)
        and ids == previous_ids[: len(ids)]
    ):
        error = "ESPN returned an older prefix of the observed play history."
    if error:
        record.update(status="feed_unavailable", error=error)
        return

    if ids[: len(previous_ids)] != previous_ids:
        LOGGER.info(
            "Resynchronizing ESPN play history (%d observed, %d current).",
            len(previous_ids),
            len(ids),
        )
    seen_order = record["seen_play_ids"]
    seen_ids = set(seen_order)
    record["status"] = snapshot.phase
    record["error"] = None
    record["last_source_fetched_at"] = snapshot.fetched_at
    record["observed_play_ids"] = ids
    seen_order.extend(play_id for play_id in ids if play_id not in seen_ids)
    record["feed_arrivals"].update(
        {
            play.id: {
                "received_at": snapshot.fetched_at,
                "wall_clock": play.wall_clock,
                "period": play.period,
                "clock": play.clock,
                "team": play.team,
                "call": play.call,
            }
            for play in snapshot.plays
            if play.id not in seen_ids and play.call and snapshot.phase == "live"
        }
    )
    if ids and ids[-1] not in seen_ids:
        record["capture_anchor"] = ids[-1]
    elif ids[-1:] != previous_ids[-1:]:
        record["capture_anchor"] = None
    _revise_matches(record, snapshot)
    _resolve_pending(record, snapshot, seen_ids, poll_started_at)
    if snapshot.phase == "final":
        _save_final(record, snapshot)
    if snapshot.phase != "live" or not snapshot.plays or record["pending"]:
        return

    anchor = snapshot.plays[-1]
    if anchor.id != record["capture_anchor"]:
        return
    state = state_for_situation(
        snapshot,
        snapshot.period,
        snapshot.clock,
        _scores(snapshot),
        game,
        rest,
        snapshot.recent_calls,
    )
    if (
        state is None
        or not state.game_seconds_remaining
        or anchor.scoring
        or anchor.penalty
        or anchor.kind.lower() in STATE_BREAKS
        or _field(anchor.after) != _field(snapshot)
        or _scores(anchor) != _scores(snapshot)
    ):
        return
    forecast = forecast_for_state(model, state, detailed=True)
    record["capture_anchor"] = None
    record["pending"] = {
        "anchor": anchor.id,
        "captured_at": now().isoformat(),
        "source_fetched_at": snapshot.fetched_at,
        "source_url": snapshot.source_url,
        "state_source": snapshot.state_source,
        "model_version": model.version,
        "period": snapshot.period,
        "clock": snapshot.clock,
        "scores": _scores(snapshot),
        "field": _field(snapshot),
        "state": asdict(state),
        "forecast": forecast,
    }


def _rest(game_id):
    from pandas import notna

    from playcall.data import DataStore

    schedules = DataStore(ROOT / "data").schedules()
    if schedules.empty:
        return None, None
    match = schedules.loc[schedules["game_id"].eq(game_id)]
    if match.empty:
        return None, None
    days = [match.iloc[0].get(f"{side}_rest") for side in ("away", "home")]
    return tuple(int(value) if notna(value) and 0 <= value <= 24 else None for value in days)


def monitor_game(
    model, game, rest, *, root=DEFAULT_RECORD_ROOT, interval=DEFAULT_INTERVAL, timeout_hours=6
):
    """Poll ESPN until final status (0) or the configured observation deadline (1)."""
    event_id = game["espn_event_id"]
    path = _record_path(event_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    kickoff = datetime.fromisoformat(game["kickoff_utc"])
    scoreboard_date = kickoff.astimezone(UTC).date().isoformat()
    deadline = kickoff + timedelta(hours=timeout_hours)
    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        record = load_live_record(event_id, root=root)
        if record.get("model_version", model.version) != model.version:
            raise ValueError(f"Recorder state is pinned to model {record['model_version']}.")
        if record["status"] == "final":
            LOGGER.info("Final status already recorded at %s.", path)
            return 0
        record.update(
            status="waiting",
            error=None,
            kickoff_utc=kickoff.isoformat(),
            deadline=deadline.isoformat(),
            model_version=model.version,
            dataset_version=getattr(model, "dataset_version", None),
            poll_interval_seconds=interval,
        )
        _publish(path, record)
        LOGGER.info("Recording ESPN event %s with model %s to %s", event_id, model.version, path)
        next_poll = max(_now(), kickoff - PREGAME_LEAD)
        failures = 0
        while (now := _now()) < deadline:
            if now < next_poll:
                sleep(min((min(next_poll, deadline) - now).total_seconds(), 60))
                continue
            poll_started_at = now
            previous_status = record["status"]
            previous_error = record["error"]
            match_count = len(record["matched"])
            try:
                snapshot = load_gamecast(event_id, game["away"], game["home"], scoreboard_date)
            except GamecastError as error:
                failures += 1
                record.update(
                    status="feed_unavailable",
                    error=str(error),
                    last_poll_at=poll_started_at.isoformat(),
                )
                delay = min(60, max(5, interval) * 2 ** min(failures - 1, 4))
            else:
                failures = 0
                record_snapshot(record, snapshot, model, game, rest, poll_started_at)
                delay = max(interval, PREGAME_INTERVAL) if snapshot.phase == "pregame" else interval
            _publish(path, record)
            if record["error"] and record["error"] != previous_error:
                LOGGER.warning("ESPN event %s: %s", event_id, record["error"])
            if previous_status != record["status"] or match_count != len(record["matched"]):
                LOGGER.info(
                    "Feed %s. %d matched forecasts.", record["status"], len(record["matched"])
                )
            if record["status"] == "final":
                return 0
            next_poll = max(_now(), poll_started_at + timedelta(seconds=delay))
        record.update(status="timeout", error="Recorder deadline reached before ESPN final status.")
        _publish(path, record)
        LOGGER.warning("Recorder deadline reached before ESPN final status.")
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL,
        help=f"Live poll seconds (default {DEFAULT_INTERVAL:g}, minimum {MIN_INTERVAL:g}).",
    )
    parser.add_argument(
        "--timeout-hours", type=float, default=6, help="Hours after scheduled kickoff."
    )
    parser.add_argument("--record-root", type=Path, default=DEFAULT_RECORD_ROOT)
    parser.add_argument("--model", type=Path, help="Override the matchup's model checkpoint.")
    parser.add_argument("--expected-model-version", help="Require the given checkpoint version.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval < MIN_INTERVAL:
        parser.error(f"--interval must be a finite number of seconds, at least {MIN_INTERVAL:g}")
    if not math.isfinite(args.timeout_hours) or not 0 < args.timeout_hours <= 168:
        parser.error("--timeout-hours must be greater than 0 and at most 168")

    from playcall.matchups import active_context, load_matchup_model

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        game = active_context()["game"]
        default_name = "panthers.joblib" if game["away"] == "CAR" else "playcall.joblib"
        model = load_matchup_model(game, args.model or ROOT / "models" / default_name)
        if args.expected_model_version and args.expected_model_version != model.version:
            parser.error(f"Expected model {args.expected_model_version}, loaded {model.version}")
        return monitor_game(
            model,
            game,
            _rest(game["game_id"]),
            root=args.record_root,
            interval=args.interval,
            timeout_hours=args.timeout_hours,
        )
    except Timeout:
        LOGGER.error(
            "Another recorder already holds the lock for ESPN event %s.", game["espn_event_id"]
        )
        return 2
    except (OSError, ValueError) as error:
        LOGGER.error("Recorder stopped: %s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
