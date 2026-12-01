import pytest
from pandas import DataFrame, isna

from playcall.panthers_model import (
    TARGET_GAME,
    PanthersModel,
    _features,
    _fit_classifiers,
    _state_frame,
    _training_plays,
)
from playcall.simulation import GameState


def _play(play_id, **fields):
    return {
        "game_id": "prior",
        "game_date": "2026-11-29",
        "play_id": play_id,
        "season": 2026,
        "season_type": "REG",
        "play_type": "run",
        "posteam": "CAR",
        "defteam": "TB",
        "posteam_type": "away",
        "down": 1,
        "ydstogo": 10,
        "yardline_100": 65,
        "game_seconds_remaining": 2800,
        "score_differential": 0,
        "qtr": 1,
        "penalty": 0,
        "qb_kneel": 0,
        "qb_spike": 0,
        "qb_scramble": 0,
        "sack": 0,
        "run_location": "left",
        "pass_length": None,
        "pass_location": None,
        "yards_gained": 3,
        "interception": 0,
        "fumble_lost": 0,
        **fields,
    }


def test_cutoff_and_recent_calls_never_use_future_or_other_offense():
    rows = [
        _play(4, play_type="pass", pass_length="short", pass_location="right"),
        _play(1),
        _play(2, posteam="TB", defteam="CAR"),
        _play(3, play_type="pass", penalty=1),
        _play(5, qb_scramble=1),
        _play(6, game_id="next_prior_game"),
        _play(7, game_id=TARGET_GAME),
        _play(8, game_date="2026-11-30"),
        _play(9, game_date="2026-12-01"),
    ]
    frame = _training_plays(DataFrame(rows)).set_index("play_id")
    assert set(frame.index) == {1, 2, 4, 5, 6}
    assert frame.loc[4, "previous_one"] == "run"
    assert frame.loc[4, "previous_two"] == "none"
    assert frame.loc[5, "previous_one"] == "pass"
    assert frame.loc[6, "previous_one"] == "none"
    assert frame.loc[4, "concept"] == "Short pass right"
    assert frame.loc[1, "concept"] == "Left run"
    assert isna(frame.loc[5, "concept"])
    assert "play_type" not in _features(frame)
    assert "yards_gained" not in _features(frame)
    assert "concept" not in _features(frame)


def test_forecast_interface_and_probabilities():
    rows = [_play(n, run_location=location) for n, location in enumerate(("left", "right"))]
    rows.extend(
        _play(n, play_type="pass", pass_length="short", pass_location=location)
        for n, location in enumerate(("left", "right"), 2)
    )
    frame = _training_plays(DataFrame(rows))
    report = {
        "model_version": "test-model",
        "dataset_version": "test-data",
        "call_counts": {"run": 2, "pass": 2},
        "label_counts": {
            "run": {"Left run": 1, "Right run": 1},
            "pass": {"Short pass left": 1, "Short pass right": 1},
        },
    }
    model = PanthersModel(
        _fit_classifiers(frame),
        {call: frame.loc[frame["play_type"].eq(call)] for call in ("run", "pass")},
        report,
    )
    state = GameState(offense="CAR", defense="TB", recent_calls=("run", "pass"))
    frame = _state_frame(state)
    assert frame.at[0, "previous_one"] == "pass"
    assert frame.at[0, "previous_two"] == "run"
    assert frame.at[0, "previous_three"] == "none"
    prediction = model.predict(state)
    assert prediction["p_run"] + prediction["p_pass"] == pytest.approx(1)
    for call in ("run", "pass"):
        options = prediction["setups"][call]["options"]
        assert sum(item["conditional_share"] for item in options) == pytest.approx(1)
        assert sum(item["weighted_share"] for item in options) == pytest.approx(
            prediction[f"p_{call}"]
        )
        outcomes = model.outcome_distribution(state, call)
        assert sum(item["probability"] for item in outcomes) == pytest.approx(1)
