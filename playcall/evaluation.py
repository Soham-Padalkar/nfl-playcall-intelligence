"""Match frozen and live forecasts against distinct sets of reported plays."""

from datetime import datetime

from playcall.simulation import list_forecasts


def frozen_opening(root, game):
    """Find the designated pregame baseline, using its recorded script in snap order."""
    kickoff = datetime.fromisoformat(game["kickoff_utc"])
    return next(
        (
            record
            for record in list_forecasts(root, game_id=game["game_id"], kind="pregame")
            if record.get("evaluation_baseline")
            and record.get("opening_script")
            and datetime.fromisoformat(record["created_at"]) < kickoff
        ),
        None,
    )


def opening_results(script, calls):
    """Count every observed eligible opening snap, including any left unforecasted."""
    rows = []
    for index, call in enumerate(calls):
        predicted = script[index]["call"] if index < len(script) else None
        rows.append(
            {
                "Snap": index + 1,
                "Frozen call": predicted or "—",
                "Actual call": call,
                "Result": "Correct"
                if predicted == call
                else "Miss"
                if predicted
                else "Unforecasted",
            }
        )
    return rows


def next_play_counts(plays, matched):
    """Score only durable matches against the latest ESPN play labels."""
    forecasts = [
        (matched[play_id]["forecast"]["call"], call)
        for play_id, call in plays
        if play_id in matched
    ]
    return sum(predicted == actual for predicted, actual in forecasts), len(forecasts), len(plays)
