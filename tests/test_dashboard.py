"""Dashboard smoke tests using isolated local assets and forecast records."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from playcall import ui, ui_forecast, ui_gamecast
from playcall.gamecast import GameSnapshot, Play, Situation
from playcall.simulation import GameState, list_forecasts, project_script
from playcall.ui_tools import _snap_alignment


class TestForecastModel:
    __test__ = False
    version = "test-model"
    dataset_version = "test-data"
    report = {"git_commit": "snapshot-test"}

    def predict(self, state):
        pass_share = 0.6 if state.down == 1 else 0.75
        if state.down == 2 and state.distance == 10:
            pass_share = 0.35
        prediction = {"p_pass": pass_share, "p_run": 1 - pass_share, "selected_model": "test"}
        return {**prediction, "setups": self.predict_setups(state, prediction)}

    call_probabilities = predict

    def predict_setups(self, state, prediction):
        return {
            "pass": {
                "options": [
                    {
                        "personnel": "12" if state.down == 1 else "11",
                        "formation": "Shotgun",
                        "concept": "Play-action pass" if state.down == 1 else "Short pass left",
                        "weighted_share": prediction["p_pass"],
                        "conditional_share": 1.0,
                        "samples": 1,
                    }
                ]
            }
        }

    def outcome_distribution(self, state, call):
        return [
            {
                "probability": 1.0,
                "yards": 3 if call == "run" else 8,
                "turnover": False,
                "touchdown": False,
                "safety": False,
            }
        ]


def isolated_app(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "DATA", tmp_path / "data")
    monkeypatch.setattr(ui, "MODEL", tmp_path / "model.joblib")
    monkeypatch.setattr(ui, "REPORT", tmp_path / "backtest.json")
    monkeypatch.setattr(ui_forecast, "PREDICTIONS", tmp_path / "predictions")
    monkeypatch.setattr(
        ui_gamecast,
        "_fetch",
        lambda *args: GameSnapshot(
            away="ATL",
            home="MIN",
            phase="pregame",
            status="Scheduled",
            fetched_at=datetime.now(UTC).isoformat(),
        ),
    )
    monkeypatch.setattr("playcall.gpu.telemetry", lambda: {"cuda_available": False})
    return AppTest.from_file(str(Path(ui.ROOT) / "app.py"), default_timeout=15).run()


def test_dashboard_pages_without_optional_assets(monkeypatch, tmp_path):
    app = isolated_app(monkeypatch, tmp_path)
    assert not app.exception
    assert app.sidebar.radio[0].options == [
        "Opening-Drive Predictor",
        "Live Prediction & Evaluation",
    ]
    for page in list(app.sidebar.radio[0].options)[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        assert app.title[0].value == page


def test_freeze_and_adaptive_entry(monkeypatch, tmp_path):
    app = isolated_app(monkeypatch, tmp_path)
    from playcall import field_simulator

    scripts = []
    render = field_simulator.simulator_html

    def capture_script(plays):
        scripts.append(plays)
        return render(plays)

    monkeypatch.setattr(field_simulator, "simulator_html", capture_script)
    game = {
        "game_id": "test-game",
        "kickoff_utc": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
    }
    monkeypatch.setattr(ui, "context", lambda: {"game": game})
    monkeypatch.setattr(ui, "get_model", TestForecastModel)
    monkeypatch.setattr(ui, "target_schedule", lambda game_id: {"away_rest": 14, "home_rest": 7})
    app.sidebar.radio[0].set_value("Opening-Drive Predictor").run()
    assert not app.exception
    opener = scripts[-1][0]
    assert (opener["down"], opener["distance"], opener["yards_to_goal"]) == (1, 10, 75)
    assert len(opener["players"]) == 11
    assert scripts[-1][3]["first_down"]
    assert scripts[-1][4]["down"] == 1
    assert scripts[-1][4]["yards_to_goal"] == 43
    assert (opener["gain"], opener["next_down"], opener["next_distance"]) == (8, 2, 2)
    next(
        field for field in app.number_input if field.label == "Yards gained on this snap"
    ).set_value(0)
    next(
        button for button in app.button if button.label == "Apply result and update script"
    ).click().run()
    assert not app.exception
    assert scripts[-1][0]["overridden"]
    assert scripts[-1][1]["distance"] == 10
    assert scripts[-1][1]["call"] == "run"
    next(
        button for button in app.button if button.label == "Gain the first down (10 yd)"
    ).click().run()
    assert not app.exception
    opener, following = scripts[-1][:2]
    assert opener["first_down"]
    assert following["start_here"]
    assert (following["down"], following["distance"], following["yards_to_goal"]) == (1, 10, 65)
    depth = next(field for field in app.slider if field.label == "Initial plays to forecast")
    depth.set_value(1).run()
    assert len(scripts[-1]) == 1
    next(
        button for button in app.button if button.label == "Gain the first down (10 yd)"
    ).click().run()
    opener, following = scripts[-1][:2]
    assert opener["first_down"]
    assert following["start_here"]
    assert (following["down"], following["distance"], following["yards_to_goal"]) == (1, 10, 65)
    rest = {field.label: field.value for field in app.number_input if "days of rest" in field.label}
    assert rest == {"Atlanta days of rest": 14, "Minnesota days of rest": 7}
    branch = next(box for box in app.selectbox if box.label == "Show a branch")
    assert len(branch.options) > 1
    branch.select_index(1).run()
    assert not app.exception
    next(button for button in app.button if button.label == "Freeze pregame forecast").click().run()
    assert not app.exception
    forecasts = list_forecasts(ui_forecast.PREDICTIONS, game_id="test-game", kind="pregame")
    assert len(forecasts) == 1
    assert forecasts[0]["forecast"]["root"]["prediction"]["p_pass"] == 0.6
    assert forecasts[0]["state"]["offense_rest"] == 14
    assert forecasts[0]["state"]["defense_rest"] == 7

    # Exercise the post-kickoff UI while preserving the frozen record.
    game["kickoff_utc"] = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    app = AppTest.from_string(
        "from playcall.ui_forecast import _manual_live\n_manual_live()", default_timeout=30
    ).run()
    assert not app.exception
    next(field for field in app.number_input if field.label == "Yards gained").set_value(3)
    next(button for button in app.button if button.label == "Record play and update").click().run()
    assert not app.exception
    records = list_forecasts(ui_forecast.PREDICTIONS, game_id="test-game", kind="adaptive")
    assert len(records) == 1
    assert records[0]["parent_id"] == forecasts[0]["id"]
    assert records[0]["actual"]["yards"] == 3
    assert records[0]["state"]["down"] == 2
    assert records[0]["state"]["distance"] == 7
    assert records[0]["forecast"]["root"]["prediction"]["p_pass"] == 0.75
    next_snap = scripts[-1][0]
    assert (next_snap["down"], next_snap["distance"], next_snap["yards_to_goal"]) == (2, 7, 72)
    assert next_snap["concept"] == "Short pass left"
    assert any("Short pass left" in entry.value for entry in app.markdown)

    next(field for field in app.number_input if field.label == "Yards gained").set_value(2)
    for label, value in (
        ("Official next down", 1),
        ("Official yards to gain", 10),
        ("Official yards to goal", 65),
    ):
        next(field for field in app.number_input if field.label == label).set_value(value)
    next(button for button in app.button if button.label == "Record play and update").click().run()
    assert not app.exception
    records = list_forecasts(ui_forecast.PREDICTIONS, game_id="test-game", kind="adaptive")
    assert len(records) == 2
    assert records[1]["parent_id"] == records[0]["id"]
    assert records[1]["state"]["down"] == 1
    assert records[1]["state"]["distance"] == 10
    assert records[1]["state"]["yardline_100"] == 65
    evaluation = ui_forecast._series(records, forecasts[0])
    assert evaluation.loc[0, "Frozen"] == 0.6
    assert evaluation.loc[1, "Adaptive"] == 0.75
    assert len(list_forecasts(ui_forecast.PREDICTIONS, kind="pregame")) == 1
    # The official-spot inputs from the prior ruling must not carry into a new play.
    next(field for field in app.number_input if field.label == "Yards gained").set_value(10)
    next(button for button in app.button if button.label == "Record play and update").click().run()
    records = list_forecasts(ui_forecast.PREDICTIONS, game_id="test-game", kind="adaptive")
    assert not app.exception
    assert len(records) == 3
    assert records[2]["actual"]["official_next"] is None
    assert (records[2]["state"]["down"], records[2]["state"]["distance"]) == (1, 10)
    assert records[2]["state"]["yardline_100"] == 55
    assert any("First down" in message.value for message in app.success)


def test_tracker_scores_only_a_captured_forecast(monkeypatch):
    from playcall import live_recorder

    before = Situation("ATL", 1, 10, 75, "ATL 25")
    after = Situation("ATL", 2, 7, 72, "ATL 28")
    snapshot = GameSnapshot(
        event_id="test",
        phase="live",
        status="In progress",
        period=1,
        clock="14:59",
        fetched_at=datetime.now(UTC).isoformat(),
        away="ATL",
        home="MIN",
        away_score=0,
        home_score=0,
        possession="ATL",
        down=1,
        distance=10,
        yardline_100=75,
        spot="ATL 25",
    )
    monkeypatch.setattr(ui_gamecast, "_fetch", lambda *args: snapshot)
    ledger = {"matched": {}}
    monkeypatch.setattr(live_recorder, "load_live_record", lambda _: ledger)
    monkeypatch.setattr(live_recorder, "pending_for_snapshot", lambda *args: None)
    monkeypatch.setattr(ui, "get_model", TestForecastModel)
    monkeypatch.setattr(ui, "scheduled_rest", lambda game_id: (14, 7))
    monkeypatch.setattr(
        ui,
        "context",
        lambda: {
            "game": {
                "game_id": "test",
                "espn_event_id": "test",
                "away": "ATL",
                "home": "MIN",
                "home_name": "Minnesota",
                "kickoff_utc": "2026-11-29T18:00:00+00:00",
            }
        },
    )
    app = AppTest.from_string(
        """
from playcall import ui
from playcall.ui_gamecast import game_tracker
game_tracker(ui.context()["game"])
""",
        default_timeout=30,
    ).run()
    assert not app.exception
    play = Play(
        "1",
        "drive",
        "ATL",
        1,
        "14:59",
        "Rush",
        "run",
        "Atlanta runs for three yards.",
        3,
        before,
        after,
        0,
        0,
        False,
        False,
        False,
    )
    snapshot = replace(
        snapshot,
        clock="14:31",
        down=2,
        distance=7,
        yardline_100=72,
        spot="ATL 28",
        plays=(play,),
        recent_calls=("run",),
    )
    ledger["matched"]["1"] = {
        "model_version": TestForecastModel.version,
        "state": {"down": 1, "distance": 10, "yardline_100": 75},
        "forecast": {"call": "pass", "probability": 0.6, "result": {"yards": 8}},
    }
    app.run()
    assert not app.exception
    assert (
        next(metric.value for metric in app.metric if metric.label == "Run/pass accuracy") == "0.0%"
    )
    row = next(table.value.iloc[0] for table in app.dataframe if "Actual yards" in table.value)
    assert row["Actual yards"] == 3
    assert row["Model forecast"] == "Pass · 60.0%"
    assert row["Projected result"] == "+8 yd"
    assert row["Next if projected result happens"] == "2nd & 2 · Pass · 75.0% · Short pass left"
    assert row["Run/pass"] == "Miss"
    assert next(metric.value for metric in app.metric if metric.label == "Concept accuracy") == "—"
    snapshot = replace(snapshot, plays=(replace(play, concept="Left run"),))
    ledger["matched"]["1"]["forecast"].update(call="run", setup={"concept": "Left run"})
    app.run()
    assert not app.exception
    assert (
        next(metric.value for metric in app.metric if metric.label == "Concept accuracy")
        == "100.0%"
    )
    ledger["excluded"] = {
        "1": {
            **ledger["matched"].pop("1"),
            "exclusion_reason": "capture_at_or_after_play",
        }
    }
    app.run()
    assert not app.exception
    row = next(table.value.iloc[0] for table in app.dataframe if "Actual yards" in table.value)
    assert row["Forecast status"] == "Late · unscored"
    assert row["Model forecast"].startswith("Run ·")
    assert row["Predicted concept"] == "Left run"
    assert row["Run/pass"] == "—"
    assert next(metric.value for metric in app.metric if metric.label == "Run/pass accuracy") == "—"
    assert next(metric.value for metric in app.metric if metric.label == "Concept accuracy") == "—"
    snapshot = replace(
        snapshot,
        plays=snapshot.plays + tuple(replace(play, id=str(i), team="MIN") for i in range(2, 16)),
    )
    app.run()
    assert not app.exception
    table = next(table.value for table in app.dataframe if "Actual yards" in table.value)
    assert len(table) == 15
    assert table.iloc[0]["Ball"] == "Minnesota ball"
    assert table.iloc[-1]["Forecast status"] == "Late · unscored"


def test_opening_accuracy_counts_unforecasted_plays_separately():
    from playcall.evaluation import opening_results

    rows = opening_results(
        [{"call": "run"}, {"call": "pass"}],
        ["run", "run", "pass"],
    )
    assert [row["Result"] for row in rows] == ["Correct", "Miss", "Unforecasted"]


def test_alignment_respects_manual_evidence():
    assert "Under-center" in _snap_alignment(0.5, 0.25, "Unknown")
    assert "Pistol-like" in _snap_alignment(3.5, 0.5, "Directly behind")
    assert "Shotgun-like" in _snap_alignment(5.5, 0.5, "Offset")
    assert "Ambiguous" in _snap_alignment(4.5, 1.0, "Directly behind")
    assert "Unknown" in _snap_alignment(5.5, None, "Offset")


def test_projected_drive_ignores_a_high_mass_path_pruned_before_the_horizon():
    def node(mass, children=(), ended=False):
        return {"mass": mass, "children": list(children), "state": {"drive_ended": ended}}

    pruned = {"call": "run", "node": node(0.5)}
    continuation = {"call": "pass", "node": node(0.2)}
    completed = {"call": "run", "node": node(0.3, [continuation])}
    mass, path = ui_forecast._likely_path(node(1, [pruned, completed]), 2)
    assert mass == 0.2
    assert [edge["call"] for _, edge in path] == ["run", "pass"]


def test_drive_uses_representative_gain_and_stops_on_overridden_turnover():
    class SplitOutcomes(TestForecastModel):
        def outcome_distribution(self, state, call):
            return [
                {"yards": yards, "turnover": False, "probability": probability}
                for yards, probability in [(0, 0.4), (4, 0.35), (8, 0.25)]
            ]

    model = SplitOutcomes()
    state = GameState()
    script = project_script(model, state, 3)
    assert script[0][1]["outcome"]["yards"] == 4
    assert script[1][0]["state"]["distance"] == 6
    assert script[1][0]["state"]["recent_calls"] == ("pass",)
    assert project_script(model, state, 3, seed=12) == project_script(model, state, 3, seed=12)
    ended = project_script(model, state, 3, overrides={0: (2, True)})
    assert len(ended) == 1
    assert ended[0][1]["node"]["state"]["end_reason"] == "turnover"
