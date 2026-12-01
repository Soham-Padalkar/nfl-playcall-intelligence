import pytest
import requests

from playcall.concept_accuracy import score_concepts
from playcall.gamecast import GamecastError, load_gamecast, parse_gamecast

EVENT = "401873084"


def status(state, name=None, period=None, clock=None):
    return {
        "type": {
            "state": state,
            "name": name,
            "completed": state == "post",
            "description": state,
        },
        "period": period,
        "displayClock": clock,
    }


def summary(state="pre", drives=None):
    return {
        "header": {
            "competitions": [
                {
                    "id": EVENT,
                    "date": "2026-11-29T18:00Z",
                    "status": status(state),
                    "competitors": [
                        {
                            "homeAway": "home",
                            "score": "7",
                            "team": {"id": "16", "abbreviation": "MIN"},
                        },
                        {
                            "homeAway": "away",
                            "score": "0",
                            "team": {"id": "1", "abbreviation": "ATL"},
                        },
                    ],
                }
            ],
        },
        "drives": drives,
    }


def field(team="1", down=1, distance=10, spot="ATL 25", yards_to_goal=75):
    return {
        "team": {"id": team},
        "down": down,
        "distance": distance,
        "possessionText": spot,
        "yardsToEndzone": yards_to_goal,
    }


def play(sequence, kind, start, end, **extra):
    return {
        "id": str(sequence),
        "sequenceNumber": str(sequence),
        "type": {"text": kind},
        "period": {"number": 1},
        "clock": {"displayValue": "13:21"},
        "start": start,
        "end": end,
        "text": kind,
        "awayScore": 0,
        "homeScore": 7,
        **extra,
    }


def drive(drive_id, team, *plays):
    return {"id": drive_id, "team": {"id": team}, "plays": list(plays)}


def parse(payload, **kwargs):
    return parse_gamecast(payload, EVENT, "ATL", "MIN", **kwargs)


def scoreboard(last_play):
    return {
        "id": EVENT,
        "status": status("in", period=1, clock="12:59"),
        "situation": {
            "lastPlay": {"id": last_play},
            "possession": "1",
            "down": 2,
            "distance": 6,
            "downDistanceText": "2nd & 6 at MIN 38",
        },
    }


def test_target_identity_and_pregame_state():
    snapshot = parse(summary(), fetched_at="2026-11-27T19:00:00+00:00")
    assert (snapshot.event_id, snapshot.away_id, snapshot.home_id) == (EVENT, "1", "16")
    assert snapshot.starts_at == "2026-11-29T18:00Z"
    assert snapshot.fetched_at == "2026-11-27T19:00:00+00:00"
    assert snapshot.phase == "pregame"
    assert snapshot.plays == snapshot.opening_plays == ()
    assert snapshot.possession is None
    assert not snapshot.complete
    with pytest.raises(GamecastError, match="does not match"):
        parse_gamecast(summary(), EVENT, "MIN", "ATL")
    with pytest.raises(GamecastError, match="did not return event"):
        parse({})


def test_drives_follow_sequence_and_classify_eligible_opening_calls():
    minnesota = field("16", spot="MIN 25")
    atlanta = field()
    punt_spot = field(down=4, distance=9, yards_to_goal=25)
    min_drive = drive("d1", "16", play(10, "Passing Touchdown", minnesota, {}, scoringPlay=True))
    kickoff = play(20, "Kickoff", field("16", down=0), atlanta)
    rush = play(21, "Rush", atlanta, field(down=2, distance=8, spot="ATL 27"), statYardage=2)
    penalty = play(22, "Penalty", rush["end"], field(down=2, distance=13, spot="ATL 22"))
    sack = play(23, "Sack", penalty["end"], punt_spot, statYardage=-4)
    punt = play(24, "Punt", punt_spot, minnesota)
    incomplete = play(31, "Pass Incompletion", atlanta, atlanta)
    second = drive("d2", "1", sack, kickoff, rush, penalty, punt)
    current = drive("d3", "1", incomplete)
    payload = summary("in", {"previous": [min_drive, second, current], "current": current})
    snapshot = parse(payload, situation=scoreboard("31"))

    assert snapshot.opening_drive.id == "d2"
    assert [p.id for p in snapshot.plays] == ["10", "20", "21", "22", "23", "24", "31"]
    assert [p.id for p in snapshot.opening_plays] == ["21", "23"]
    assert snapshot.recent_calls == ("run", "pass", "pass")
    assert (snapshot.current_drive.id, [d.id for d in snapshot.prior_drives]) == (
        "d3",
        ["d1", "d2"],
    )
    assert snapshot.plays[1].after.yardline_100 == 75
    assert snapshot.plays[5].before.yardline_100 == 75
    assert snapshot.plays[5].before.spot == "ATL 25"
    assert snapshot.complete
    assert (snapshot.possession, snapshot.down, snapshot.distance, snapshot.yardline_100) == (
        "ATL",
        2,
        6,
        38,
    )
    assert snapshot.state_source == "scoreboard"
    assert snapshot.clock == "12:59"


def test_current_drive_update_merges_partial_repeat_and_uses_latest_play_end():
    initial = play(1, "Rush", field(), field(down=2, distance=5, spot="ATL 30"))
    latest = play(2, "Pass Reception", initial["end"], field(spot="MIN 48"))
    payload = summary(
        "in",
        {
            "previous": [drive("d1", "1", initial)],
            "current": drive("d1", "1", latest),
        },
    )
    snapshot = parse(payload)
    assert snapshot.state_source == "last_play"
    assert snapshot.yardline_100 == 48
    assert snapshot.clock == "13:21"
    assert len(snapshot.opening_plays) == 2
    assert snapshot.prior_drives == ()
    assert not parse(payload, situation=scoreboard("3")).complete


@pytest.mark.parametrize("state,name", [("in", "STATUS_HALFTIME"), ("post", "STATUS_FINAL")])
def test_break_and_final_hold_next_snap_state(state, name):
    last = play(1, "Rush", field(), field())
    payload = summary(state, {"current": drive("d1", "1", last)})
    payload["header"]["competitions"][0]["status"] = status(state, name=name)
    snapshot = parse(payload)
    assert not snapshot.complete
    assert snapshot.possession is None
    if state == "post":
        assert snapshot.phase == "final"
        assert snapshot.current_drive is None


def test_no_play_spike_fumble_and_scoring_are_handled_without_inventing_state():
    initial = field()
    no_play = play(1, "Pass Incompletion", initial, initial, text="Penalty - No Play")
    spike = play(2, "Pass Incompletion", initial, initial, text="QB spikes the ball")
    fumble = play(
        3,
        "Fumble Recovery (Opponent)",
        initial,
        field("16", spot="ATL 25"),
        text="QB pass to WR. WR FUMBLES",
        isTurnover=True,
    )
    touchdown = play(4, "Rushing Touchdown", field("16", spot="ATL 25"), {}, scoringPlay=True)
    snapshot = parse(
        summary(
            "in",
            {
                "previous": [
                    drive("d1", "1", no_play, spike, fumble),
                    drive("d2", "16", touchdown),
                ]
            },
        )
    )
    assert [p.call for p in snapshot.plays] == [None, None, "pass", "run"]
    assert snapshot.plays[2].after.possession == "MIN"
    assert snapshot.plays[2].turnover
    assert snapshot.plays[3].scoring
    assert snapshot.plays[3].after.down is None
    assert not snapshot.complete


def test_summary_load_handles_unavailable_scoreboard_without_writes(monkeypatch):
    calls = []
    prior = field()
    last = play(1, "Rush", prior, field(down=2, distance=4, spot="ATL 31"))

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return summary("in", {"current": drive("d1", "1", last)})

    def request(url, params, timeout):
        calls.append((url.rsplit("/", 1)[-1], params, timeout))
        if url.endswith("scoreboard"):
            raise requests.Timeout("test timeout")
        return Response()

    monkeypatch.setattr("playcall.gamecast.requests.get", request)
    snapshot = load_gamecast()

    assert calls == [("summary", {"event": EVENT}, 7), ("scoreboard", {"dates": "20261129"}, 7)]
    assert snapshot.complete
    assert snapshot.state_source == "last_play"
    assert snapshot.yardline_100 == 69


@pytest.mark.parametrize(
    "kind,description,expected",
    [
        ("Rush", "B.Robinson left tackle to ATL 28 for 11 yards.", "Left run"),
        ("Rush", "B.Robinson up the middle to ATL 39 for 5 yards.", "Middle run"),
        ("Rush", "(Shotgun) M.Penix scrambles right tackle to MIN 8.", None),
        ("Pass Reception", "M.Penix pass short middle to D.London.", "Short pass middle"),
        ("Pass Incompletion", "M.Penix pass incomplete deep left to K.Pitts.", "Deep pass left"),
        ("Pass Reception", "M.Penix screen pass to B.Robinson for 15 yards.", "Screen pass"),
        (
            "Pass Interception Return",
            "M.Penix pass deep right intended for D.London INTERCEPTED by B.Murphy.",
            "Deep pass right",
        ),
        ("Pass Reception", "M.Penix pass to D.London for 29 yards.", None),
        ("Sack", "M.Penix sacked for a loss.", None),
        ("Kickoff", "D.London right end for a 99-yard return.", None),
        ("Rush", "B.Robinson left tackle. PENALTY on ATL, Holding - No Play.", None),
    ],
)
def test_concept_labels_only_explicit_comparable_action(kind, description, expected):
    raw = play(1, kind, field(), field(), text=description)
    snapshot = parse(summary("post", {"previous": [drive("d1", "1", raw)]}))
    assert snapshot.plays[0].concept == expected


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"wallclock": "2026-11-29T18:07:28Z"}, "2026-11-29T18:07:28Z"),
        ({"wallClock": "2026-11-29T12:07:28.100-06:00"}, "2026-11-29T12:07:28.100-06:00"),
        ({"wallclock": "2026-11-29T18:07:28"}, None),
        ({"wallclock": "2026-02-29T18:07:28Z"}, None),
        ({"wallclock": "2026-11-29T18:07:28+01:99"}, None),
        ({"modified": "2026-11-29T18:07:28Z"}, None),
    ],
)
def test_play_wall_clock_preserves_source_provenance(fields, expected):
    raw = play(1, "Rush", field(), field(), **fields)
    snapshot = parse(summary("post", {"previous": [drive("d1", "1", raw)]}))
    assert snapshot.plays[0].wall_clock == expected


def test_concept_scores_track_unobservable_actuals_and_unsupported_forecasts():
    predictions = ["Left tackle run", "Deep pass left", "Slant target", "Short pass right"]
    actuals = ["Left run", "Deep pass middle", "Short pass right", None]
    assert score_concepts(predictions, actuals) == {
        "eligible": 4,
        "observed": 3,
        "forecast_comparable": 3,
        "scored": 2,
        "correct": 1,
        "accuracy": 0.5,
        "coverage": 0.5,
    }
    assert score_concepts([None], ["Left run"])["accuracy"] is None
    assert score_concepts([], [])["coverage"] is None
    with pytest.raises(ValueError):
        score_concepts(["Left run"], [])
