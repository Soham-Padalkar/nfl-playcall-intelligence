import json

import pandas as pd
import pytest

from playcall.data import DataStore
from playcall.lineups import (
    WEEK_12_DEPTH_URL,
    WEEK_12_PRACTICE_URL,
    lineup_for,
    load_lineup_evidence,
)


@pytest.mark.parametrize(
    ("package", "skill_slots"),
    [
        ("11", ["RB1", "TE1", "WR1", "WR2", "WR3"]),
        ("22", ["RB1", "RB2", "TE1", "TE2", "WR1"]),
        ("01", ["TE1", "WR1", "WR2", "WR3", "WR4"]),
        ("10", ["RB1", "WR1", "WR2", "WR3", "WR4"]),
        ("1 RB, 2 TE, 2 WR", ["RB1", "TE1", "TE2", "WR1", "WR2"]),
        ("55", ["SK1", "SK2", "SK3", "SK4", "SK5"]),
        (None, ["SK1", "SK2", "SK3", "SK4", "SK5"]),
    ],
)
def test_personnel_always_has_11_slots_without_cache(package, skill_slots):
    lineup = lineup_for(package)
    assert [row["slot"] for row in lineup] == ["LT", "LG", "C", "RG", "RT", "QB", *skill_slots]
    assert all(row["name"] is None and row["number"] is None for row in lineup)


def _write_cache(store, source, rows, published="2026-11-25T17:59:00Z"):
    store.raw.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(store.raw / f"{source}.parquet")
    path = store.raw / f"{source}.json"
    path.write_text(json.dumps({"epoch": published, "url": f"https://example.test/{source}"}))


def test_week_12_team_depth_and_practice_are_cutoff_gated(tmp_path):
    store = DataStore(tmp_path)
    _write_cache(
        store,
        "rosters_2026",
        [
            {
                "team": "ATL",
                "week": 12,
                "full_name": "Kyle Pitts",
                "jersey_number": 8,
                "headshot_url": "https://static.www.nfl.com/image/kyle-pitts.png",
            },
            {"team": "ATL", "week": 12, "full_name": "Jahan Dotson", "jersey_number": 4},
        ],
    )
    earlier = load_lineup_evidence(store, season=2026, week=12, as_of="2026-11-24T20:58:59Z")
    assert earlier.depth_timestamp is None
    assert earlier.roster_week is None
    assert earlier.injury_week is None

    before_practice = load_lineup_evidence(
        store, season=2026, week=12, as_of="2026-11-25T21:19:59Z"
    )
    assert before_practice.depth_source == WEEK_12_DEPTH_URL
    assert before_practice.roster_week == 12
    assert before_practice.injury_week is None

    evidence = load_lineup_evidence(store, season=2026, week=12, as_of="2026-11-26")
    eleven = {row["slot"]: row for row in lineup_for("11", evidence)}
    twenty_two = {row["slot"]: row for row in lineup_for("22", evidence)}
    assert evidence.injury_source == WEEK_12_PRACTICE_URL
    assert len({row["name"] for row in eleven.values()}) == 11
    assert eleven["TE1"]["number"] == 8
    assert eleven["TE1"]["headshot_url"] == "https://static.www.nfl.com/image/kyle-pitts.png"
    assert twenty_two["TE2"]["headshot_url"] is None
    assert eleven["WR3"]["number"] == 4
    assert "Did not practice Nov 25" in eleven["WR3"]["status"]
    assert "Game status unknown" in eleven["WR3"]["status"]
    assert twenty_two["RB2"]["name"] == "Khalil Herbert"
    assert twenty_two["TE2"]["name"] == "Charlie Woerner"


def test_cache_uses_pre_cutoff_depth_and_same_week_availability(tmp_path):
    store = DataStore(tmp_path)
    first, future = "2026-11-19T12:00:00Z", "2026-11-26T12:00:00Z"
    _write_cache(
        store,
        "depth_2026",
        [
            dict(team="ATL", dt=stamp, pos_abb=pos, pos_rank=rank, player_name=name)
            for stamp, pos, rank, name in [
                (first, "LT", 1, "Out Player"),
                (first, "LT", 2, "Reserve Player"),
                (first, "LT", 3, "Swing Tackle"),
                (first, "RT", 1, "Swing Tackle"),
                (first, "RT", 2, "Questionable Tackle"),
                (future, "LT", 1, "Future Tackle"),
                (future, "RT", 1, "Future Guard"),
            ]
        ],
    )
    _write_cache(
        store,
        "rosters_2026",
        [{"team": "ATL", "week": 11, "full_name": "Reserve Player", "status": "RES"}],
    )
    _write_cache(
        store,
        "injuries_2026",
        [
            dict(team="ATL", week=week, full_name=name, report_status=status)
            for week, name, status in [
                (11, "Out Player", "Out"),
                (10, "Swing Tackle", "Out"),
                (11, "Questionable Tackle", "Questionable"),
            ]
        ],
    )
    evidence = load_lineup_evidence(store, season=2026, week=11, as_of="2026-11-25")
    lineup = {row["slot"]: row for row in lineup_for("11", evidence)}
    assert evidence.depth_timestamp == "2026-11-19T12:00:00+00:00"
    assert lineup["LT"]["name"] == "Swing Tackle"
    assert lineup["RT"]["name"] == "Questionable Tackle"
    assert lineup["RT"]["status"] == "Questionable"
    assert lineup["QB"]["name"] is None


def test_game_designation_supersedes_team_practice_snapshot(tmp_path):
    store = DataStore(tmp_path)
    _write_cache(
        store,
        "injuries_2026",
        [{"team": "ATL", "week": 12, "full_name": "Jahan Dotson", "report_status": "Out"}],
        published="2026-11-27T21:20:00Z",
    )
    evidence = load_lineup_evidence(store, season=2026, week=12, as_of="2026-11-28")
    lineup = {row["slot"]: row for row in lineup_for("11", evidence)}
    assert evidence.injury_source == "https://example.test/injuries_2026"
    assert lineup["WR3"]["name"] == "Beaux Collins"
