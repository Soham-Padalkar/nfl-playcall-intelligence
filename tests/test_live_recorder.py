import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from playcall import live_recorder as recorder
from playcall.gamecast import GamecastError, GameSnapshot, Play, Situation

EVENT = "401873084"
KICKOFF = datetime(2026, 11, 29, 18, tzinfo=UTC)
GAME = {"espn_event_id": EVENT, "away": "ATL", "home": "MIN", "kickoff_utc": KICKOFF.isoformat()}
ATL25 = Situation("ATL", 1, 10, 75, "ATL 25")
ATL28 = Situation("ATL", 2, 7, 72, "ATL 28")
MIN30 = Situation("MIN", 1, 10, 70, "MIN 30")


def play(play_id, before, after, *, call=None, kind="Kickoff", penalty=False):
    return Play(
        id=play_id,
        drive_id="a",
        team=before.possession,
        period=1,
        clock="14:55",
        kind=kind,
        call=call,
        text=kind,
        yards=3 if call else None,
        before=before,
        after=after,
        away_score=0,
        home_score=0,
        scoring=False,
        turnover=False,
        penalty=penalty,
    )


KICK = play("1", Situation(), ATL25)
RUSH = replace(
    play("2", ATL25, ATL28, call="run", kind="Rush"),
    wall_clock=(KICKOFF + timedelta(seconds=10)).isoformat(),
    concept="Inside run",
)
PENALTY = play("3", ATL25, ATL25, kind="Penalty", penalty=True)


def snapshot(seconds, *plays, state=ATL25, phase="live"):
    return GameSnapshot(
        possession=state.possession,
        down=state.down,
        distance=state.distance,
        yardline_100=state.yardline_100,
        spot=state.spot,
        period=1,
        clock="15:00" if state == ATL25 else "14:55",
        away="ATL",
        home="MIN",
        away_score=0,
        home_score=0,
        event_id=EVENT,
        phase=phase,
        state_source="scoreboard",
        fetched_at=(KICKOFF + timedelta(seconds=seconds)).isoformat(),
        plays=plays,
        opening_plays=tuple(p for p in plays if p.drive_id == "a" and p.call),
        recent_calls=tuple(p.call for p in plays if p.call),
    )


class Model:
    version = "model-v1"

    def __init__(self):
        self.states = []

    def predict(self, state):
        self.states.append(state)
        return {"p_pass": 0.45, "p_run": 0.55}

    def outcome_distribution(self, state, call):
        return [{"yards": 3, "turnover": False, "probability": 1.0}]


def observe(record, model, seconds, *plays, poll_started_at=None, **kwargs):
    feed = snapshot(seconds, *plays, **kwargs)
    fetched = datetime.fromisoformat(feed.fetched_at)
    recorder.record_snapshot(
        record,
        feed,
        model,
        GAME,
        (14, 7),
        poll_started_at or fetched,
        now=lambda: fetched + timedelta(milliseconds=50),
    )
    return feed


def test_restart_matches_only_the_forecast_captured_before_result(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    live = observe(record, model, 2, KICK)
    captured = record["pending"]
    assert recorder.pending_for_snapshot(record, live) is captured
    assert recorder.pending_for_snapshot(record, replace(live, possession="MIN")) is None
    assert captured["model_version"] == "model-v1"
    assert captured["state"]["offense_rest"] == 14
    assert captured["forecast"]["call"] == "run"
    assert captured is observe_repeat(record, model)
    assert len(model.states) == 1
    path = tmp_path / f"{EVENT}.json"
    recorder._publish(path, record)

    restarted = recorder.load_live_record(EVENT, root=tmp_path)
    actual = observe(restarted, model, 12, KICK, RUSH, state=ATL28)
    assert restarted["matched"][RUSH.id]["actual"]["yards"] == 3
    assert restarted["matched"][RUSH.id]["captured_at"] == captured["captured_at"]
    assert restarted["matched"][RUSH.id]["matched_at"] == actual.fetched_at
    assert restarted["matched"][RUSH.id]["result_poll_started_at"] > captured["captured_at"]
    assert restarted["matched"][RUSH.id]["actual"]["wall_clock"] == RUSH.wall_clock
    assert restarted["pending"]["anchor"] == RUSH.id
    observe(restarted, model, 20, KICK, RUSH, state=Situation(), phase="final")
    assert restarted["status"] == "final"
    assert restarted["pending"] is None
    assert list(restarted["matched"]) == [RUSH.id]
    assert restarted["final_opening_calls"] == ["run"]
    assert restarted["final_opening_play_ids"] == [RUSH.id]
    assert restarted["final_play_calls"] == [
        {"id": RUSH.id, "team": "ATL", "call": "run", "concept": "Inside run"}
    ]
    assert restarted["final_score"] == {"away": 0, "home": 0}


def observe_repeat(record, model):
    observe(record, model, 8, KICK)
    return record["pending"]


@pytest.mark.parametrize(
    "new_plays,poll_started_at",
    [
        ((PENALTY, RUSH), None),
        ((replace(RUSH, before=ATL28),), None),
        ((replace(RUSH, period=2),), None),
        ((replace(RUSH, clock="15:01"),), None),
        ((RUSH,), KICKOFF + timedelta(seconds=2)),
    ],
)
def test_rejects_intervention_mismatched_state_and_capture_after_poll(
    tmp_path, new_plays, poll_started_at
):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2, KICK)
    observe(record, model, 20, KICK, *new_plays, state=ATL28, poll_started_at=poll_started_at)
    assert record["matched"] == {}


def test_pregame_late_start_and_regressed_feed_cannot_backfill(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, -15, phase="pregame")
    observe(record, model, 2, KICK, RUSH, state=ATL28)
    assert record["matched"] == {}
    assert record["pending"]["anchor"] == RUSH.id
    observe(record, model, 8, KICK)
    assert record["status"] == "feed_unavailable"
    assert record["pending"]["anchor"] == RUSH.id
    observe(record, model, 12, KICK, RUSH, state=ATL28)
    assert record["matched"] == {}
    assert len(model.states) == 1


@pytest.mark.parametrize(
    "wall_clock,reason",
    [
        (None, "missing_play_wall_clock"),
        ("2026-11-29T18:00:01Z", "capture_at_or_after_play"),
        ("2026-11-29T18:00:02.050000Z", "capture_at_or_after_play"),
        ("2026-11-29T19:00:00Z", "play_wall_clock_after_result_fetch"),
    ],
)
def test_feed_publication_order_does_not_establish_presnap_timing(tmp_path, wall_clock, reason):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2, KICK)
    captured = record["pending"]
    observe(record, model, 12, KICK, replace(RUSH, wall_clock=wall_clock), state=ATL28)
    assert record["matched"] == {}
    excluded = record["excluded"][RUSH.id]
    assert excluded["captured_at"] == captured["captured_at"]
    assert excluded["actual"]["wall_clock"] == wall_clock
    assert excluded["exclusion_reason"] == reason


def test_legacy_matches_are_excluded_when_read_without_changing_saved_evidence(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2, KICK)
    observe(record, model, 12, KICK, RUSH, state=ATL28)
    original = record["matched"][RUSH.id]
    original["actual"].pop("wall_clock")
    record.pop("excluded")
    record.pop("seen_play_ids")
    record.pop("capture_anchor")
    path = tmp_path / f"{EVENT}.json"
    recorder._publish(path, record)
    saved = path.read_bytes()
    saved_match = json.loads(saved)["matched"][RUSH.id]

    recovered = recorder.load_live_record(EVENT, root=tmp_path)
    assert recovered["matched"] == {}
    assert recovered["excluded"][RUSH.id] == {
        **saved_match,
        "exclusion_reason": "missing_play_wall_clock",
    }
    assert path.read_bytes() == saved


def test_inserted_history_preserves_pending_match_and_continues_capturing(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    early = replace(KICK, id="0")
    second = replace(RUSH, id="4", before=ATL28, wall_clock="2026-11-29T18:00:15Z")
    observe(record, model, 2, KICK)
    observe(record, model, 12, early, KICK, RUSH, state=ATL28)
    assert list(record["matched"]) == [RUSH.id]
    assert record["pending"]["anchor"] == RUSH.id
    observe(record, model, 20, KICK, RUSH, second, state=ATL28)
    assert record["status"] == "live"
    assert list(record["matched"]) == [RUSH.id, second.id]


def test_rewound_history_cannot_duplicate_or_create_retrospective_forecast(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    replacement = replace(KICK, id="4")
    observe(record, model, 2, KICK)
    observe(record, model, 12, KICK, RUSH, state=ATL28)
    observe(record, model, 20, replacement, KICK)
    observe(record, model, 25, replacement, KICK)
    assert record["pending"] is None
    observe(record, model, 30, replacement, KICK, RUSH, state=ATL28)
    assert record["pending"] is None
    assert list(record["matched"]) == [RUSH.id]
    assert len(model.states) == 2


def test_timing_correction_removes_previously_scored_forecast(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2, KICK)
    observe(record, model, 12, KICK, RUSH, state=ATL28)
    revised = replace(RUSH, wall_clock="2026-11-29T18:00:01Z")
    observe(record, model, 20, KICK, revised, state=ATL28)
    assert record["matched"] == {}
    assert record["excluded"][RUSH.id]["exclusion_reason"] == "capture_at_or_after_play"
    assert record["excluded"][RUSH.id]["original_actual"]["wall_clock"] == RUSH.wall_clock


def test_result_revised_to_penalty_is_audited_and_removed_from_matches(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2, KICK)
    observe(record, model, 12, KICK, RUSH, state=ATL28)
    observe(record, model, 20, KICK, replace(PENALTY, id=RUSH.id), phase="final")
    assert record["matched"] == {}
    revision = record["invalidated"][RUSH.id]
    assert revision["actual"]["call"] == "run"
    assert revision["revised_actual"]["penalty"]


def test_forecast_requires_anchored_complete_atlanta_state(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2)
    observe(record, model, 8, KICK, state=MIN30)
    observe(record, model, 12, KICK, state=ATL28)
    assert record["pending"] is None
    assert model.states == []


def test_worker_retries_and_stops_at_final(monkeypatch, tmp_path):
    wall = [KICKOFF - timedelta(minutes=2, seconds=5)]
    polled_at = []

    def load(event_id, away, home, scoreboard_date):
        assert (event_id, away, home) == (EVENT, "ATL", "MIN")
        assert scoreboard_date == KICKOFF.date().isoformat()
        polled_at.append(wall[0])
        if len(polled_at) <= 2:
            raise GamecastError("network unavailable")
        if len(polled_at) == 3:
            return snapshot(-105, KICK)
        timed_rush = replace(RUSH, wall_clock=(KICKOFF - timedelta(seconds=102)).isoformat())
        return snapshot(-100, KICK, timed_rush, phase="final")

    def advance(seconds):
        wall[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(recorder, "_now", lambda: wall[0])
    monkeypatch.setattr(recorder, "sleep", advance)
    monkeypatch.setattr(recorder, "load_gamecast", load)
    original = recorder.record_snapshot

    def record_at_poll(*args):
        original(*args, now=lambda: wall[0] + timedelta(milliseconds=50))

    monkeypatch.setattr(recorder, "record_snapshot", record_at_poll)
    status = recorder.monitor_game(Model(), GAME, (14, 7), root=tmp_path)
    assert status == 0
    assert [(value - KICKOFF).total_seconds() for value in polled_at] == [-120, -115, -105, -102]
    saved = recorder.load_live_record(EVENT, root=tmp_path)
    assert saved["status"] == "final"
    assert saved["poll_interval_seconds"] == 3
    assert list(saved["matched"]) == [RUSH.id]
    assert saved["error"] is None


def test_worker_stops_at_deadline_when_feed_is_unavailable(monkeypatch, tmp_path):
    wall = [KICKOFF]
    polls = []

    def load(*_):
        polls.append(wall[0])
        raise GamecastError("network unavailable")

    def advance(seconds):
        wall[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(recorder, "_now", lambda: wall[0])
    monkeypatch.setattr(recorder, "sleep", advance)
    monkeypatch.setattr(recorder, "load_gamecast", load)
    assert recorder.monitor_game(Model(), GAME, (14, 7), root=tmp_path, timeout_hours=0.01) == 1
    assert [(value - KICKOFF).total_seconds() for value in polls] == [0, 5, 15, 35]
    assert recorder.load_live_record(EVENT, root=tmp_path)["status"] == "timeout"


def test_completed_dump_with_corrected_history_invalidates_removed_match(tmp_path):
    record = recorder.load_live_record(EVENT, root=tmp_path)
    model = Model()
    observe(record, model, 2, KICK)
    observe(record, model, 10, KICK, RUSH, state=ATL28)
    observe(record, model, 20, KICK, PENALTY, phase="final")
    assert record["status"] == "final"
    assert record["final_opening_calls"] == []
    assert record["matched"] == {}
    assert record["invalidated"][RUSH.id]["revised_actual"] is None
