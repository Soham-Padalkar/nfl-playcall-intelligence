"""Select the game without changing the archived Atlanta forecast configuration."""

import json
import os
from pathlib import Path

ATLANTA_CONTEXT = Path(__file__).with_name("context.json")
PANTHERS_GAME = {
    "game_id": "2026_12_CAR_TB",
    "espn_event_id": "401873094",
    "date": "2026-11-30",
    "kickoff_utc": "2026-12-01T01:15:00+00:00",
    "away": "CAR",
    "home": "TB",
    "away_name": "Carolina",
    "home_name": "Tampa Bay",
    "away_mascot": "Panthers",
    "home_mascot": "Buccaneers",
    "stadium": "Raymond James Stadium",
    "week": 12,
}


def active_context():
    matchup = os.environ.get("NFL_MATCHUP", "atl-min")
    if matchup == "car-tb":
        return {"game": PANTHERS_GAME.copy(), "caller": "Unknown"}
    if matchup != "atl-min":
        raise ValueError(f"Unknown NFL matchup: {matchup}")
    context = json.loads(ATLANTA_CONTEXT.read_text(encoding="utf-8"))
    context["game"].update(
        away_name="Atlanta",
        home_name="Minnesota",
        away_mascot="Falcons",
        home_mascot="Vikings",
        week=12,
    )
    return context


def load_matchup_model(game, path):
    if game.get("away") == "CAR":
        from playcall.panthers_model import load_panthers_model

        return load_panthers_model(path)

    from playcall.models import load_models

    return load_models(path)
