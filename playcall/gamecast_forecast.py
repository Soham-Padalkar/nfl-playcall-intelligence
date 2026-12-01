"""Shared state and forecast construction for ESPN Gamecast."""

from playcall.simulation import GameState, representative_outcome


def state_for_situation(situation, period, clock, scores, game, rest, recent):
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


def forecast_for_state(model, state, *, detailed=False):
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
