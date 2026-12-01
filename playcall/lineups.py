"""Resolve projected offensive identities from dated depth and availability evidence."""

import re
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd

from playcall.presnap import personnel_code

BASE_SLOTS = ("LT", "LG", "C", "RG", "RT", "QB")
SKILL_POSITIONS = ("RB", "TE", "WR")
WEEK_12_DEPTH = {
    "LT": ("Jake Matthews", "Cameron Williams"),
    "LG": ("Matthew Bergeron", "Kyle Hinton"),
    "C": ("Corey Levin",),
    "RG": ("Chris Lindstrom", "Andrew Vorhees"),
    "RT": ("Jawaan Taylor", "Ethan Onianwa"),
    "QB": ("Michael Penix Jr.", "Tua Tagovailoa", "Andy Dalton", "Jack Strand"),
    "RB1": ("Bijan Robinson", "Khalil Herbert"),
    "TE1": ("Kyle Pitts Sr.", "Austin Hooper"),
    "TE2": ("Charlie Woerner", "Nick Muse"),
    "WR1": ("Drake London", "Chris Blair"),
    "WR2": ("Olamide Zaccheaus", "Zachariah Branch"),
    "WR3": ("Jahan Dotson", "Beaux Collins"),
}
WEEK_12_DEPTH_TIME = "2026-11-24T20:59:00+00:00"
WEEK_12_DEPTH_URL = (
    "https://www.atlantafalcons.com/news/atlanta-falcons-week-12-depth-chart-vs-minnesota-vikings"
)
WEEK_12_PRACTICE_TIME = "2026-11-25T21:20:00+00:00"
WEEK_12_PRACTICE_URL = (
    "https://www.atlantafalcons.com/news/falcons-injury-report-matthew-bergeron"
    "-demarcco-hellams-vikings"
)
WEEK_12_DNP = {
    "Matthew Bergeron": "back",
    "Zachariah Branch": "hamstring",
    "Jahan Dotson": "hamstring",
}
INELIGIBLE_ROSTER = {"CUT", "DEV", "RES", "RET", "SUS"}


@dataclass
class LineupEvidence:
    """Input for a projection, with provenance for the field caption."""

    as_of: str
    depth_timestamp: str | None = None
    depth_source: str | None = None
    supplemental_depth_timestamp: str | None = None
    supplemental_depth_source: str | None = None
    roster_week: int | None = None
    roster_source: str | None = None
    injury_week: int | None = None
    injury_source: str | None = None
    injury_timestamp: str | None = None
    practice_source: str | None = None
    practice_timestamp: str | None = None
    depth: dict = field(default_factory=dict)
    by_slot: dict = field(default_factory=dict)
    roster: dict = field(default_factory=dict)
    injuries: dict = field(default_factory=dict)


def _text(value):
    return None if pd.isna(value) else str(value).strip() or None


def _name_key(name):
    words = re.findall(r"[a-z0-9]+", (name or "").casefold())
    if words and words[-1] in {"jr", "sr", "ii", "iii", "iv"}:
        words.pop()
    return "".join(words)


def _keys(row):
    return tuple(
        filter(
            None,
            (_text(row.get("gsis_id")), _name_key(_text(row.get("name")))),
        )
    )


def _index(frame):
    return {key: row for row in frame.to_dict("records") for key in _keys(row)}


def _lookup(index, row):
    return next((index[key] for key in _keys(row) if key in index), {})


def _cutoff(value):
    result = pd.to_datetime(value, utc=True)
    if (isinstance(value, date) and not isinstance(value, datetime)) or re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", str(value)
    ):
        return result.replace(hour=23, minute=59, second=59, microsecond=999999, nanosecond=999)
    return result


def _week_rows(frame, team, week):
    if not {"team", "week"} <= set(frame.columns):
        return frame.iloc[:0]
    weeks = pd.to_numeric(frame["week"], errors="coerce")
    return frame.loc[frame["team"].eq(team) & weeks.eq(week)]


def _published(source, cutoff):
    stamp = pd.to_datetime(
        source.get("epoch") or source.get("retrieved_at"), utc=True, errors="coerce"
    )
    return bool(pd.notna(stamp) and stamp <= cutoff)


def load_lineup_evidence(store, *, season, week, as_of, team="ATL"):
    """Read the latest pre-cutoff depth and target-week roster and injury evidence."""
    cutoff = _cutoff(as_of)
    evidence = LineupEvidence(as_of=cutoff.isoformat())
    manifest = store.manifest()["sources"]
    depth_source = manifest.get(f"depth_{season}", {})
    depth = store.depth_charts([season])

    if {"dt", "team", "pos_abb", "pos_rank", "player_name"} <= set(depth.columns):
        depth = depth.loc[depth["team"].eq(team)].copy()
        stamps = pd.to_datetime(depth["dt"], utc=True, errors="coerce")
        newest = stamps.loc[stamps.le(cutoff)].max()
        if pd.notna(newest):
            current = depth.loc[stamps.eq(newest)].sort_values("pos_rank", kind="stable")
            current = current.rename(columns={"player_name": "name"})
            evidence.depth = {
                position: rows.to_dict("records") for position, rows in current.groupby("pos_abb")
            }
            evidence.depth_timestamp = newest.isoformat()
            evidence.depth_source = depth_source.get("url")

    roster_source = manifest.get(f"rosters_{season}", {})
    if _published(roster_source, cutoff):
        roster = _week_rows(store.rosters([season]), team, week)
        if not roster.empty:
            evidence.roster = _index(roster.rename(columns={"full_name": "name"}))
            evidence.roster_week = week
            evidence.roster_source = roster_source.get("url")

    injury_source = manifest.get(f"injuries_{season}", {})
    if _published(injury_source, cutoff):
        injuries = _week_rows(store.injuries([season]), team, week)
        if not injuries.empty:
            evidence.injuries = _index(injuries.rename(columns={"full_name": "name"}))
            evidence.injury_week = week
            evidence.injury_source = injury_source.get("url")
            evidence.injury_timestamp = pd.to_datetime(
                injury_source.get("epoch") or injury_source.get("retrieved_at"), utc=True
            ).isoformat()

    if (team, season, week) == ("ATL", 2026, 12):
        if pd.Timestamp(WEEK_12_DEPTH_TIME) <= cutoff:
            evidence.by_slot = WEEK_12_DEPTH
            evidence.supplemental_depth_timestamp = evidence.depth_timestamp
            evidence.supplemental_depth_source = evidence.depth_source
            evidence.depth_timestamp = WEEK_12_DEPTH_TIME
            evidence.depth_source = WEEK_12_DEPTH_URL
        if pd.Timestamp(WEEK_12_PRACTICE_TIME) <= cutoff:
            evidence.practice_source = WEEK_12_PRACTICE_URL
            evidence.practice_timestamp = WEEK_12_PRACTICE_TIME
            for name, injury in WEEK_12_DNP.items():
                evidence.injuries.setdefault(
                    _name_key(name), {"practice_status": f"Did not practice Nov 25 ({injury})"}
                )
            if evidence.injury_week is None:
                evidence.injury_week = week
                evidence.injury_source = WEEK_12_PRACTICE_URL
                evidence.injury_timestamp = WEEK_12_PRACTICE_TIME
    return evidence


def _slot_positions(personnel):
    code = personnel_code(personnel, offense=True)
    if pd.isna(code) or not re.fullmatch(r"[0-5]{2}", code):
        return {slot: slot for slot in BASE_SLOTS} | {f"SK{i}": "SK" for i in range(1, 6)}
    backs, ends = map(int, code)
    receivers = 5 - backs - ends
    if receivers < 0:
        return _slot_positions(None)
    return {slot: slot for slot in BASE_SLOTS} | {
        f"{position}{i}": position
        for position, count in zip(SKILL_POSITIONS, (backs, ends, receivers), strict=True)
        for i in range(1, count + 1)
    }


def _selection(candidates, evidence, used):
    for player in candidates:
        name = _text(player.get("name"))
        roster = _lookup(evidence.roster, player)
        injury = _lookup(evidence.injuries, player)
        ids = set(_keys(player)) | set(_keys(roster))
        game_status = _text(injury.get("report_status"))
        if (
            not name
            or ids & used
            or roster.get("status") in INELIGIBLE_ROSTER
            or (game_status or "").casefold() == "out"
        ):
            continue
        used.update(ids)
        number = pd.to_numeric(roster.get("jersey_number"), errors="coerce")
        practice = _text(injury.get("practice_status"))
        status = game_status or "Game status unknown"
        if practice:
            status = f"{practice} · {status}"
        headshot = _text(roster.get("headshot_url"))
        if not re.fullmatch(
            r"https://(?:static\.www\.nfl\.com|a\.espncdn\.com)/[^\s]+", headshot or ""
        ):
            headshot = None
        return {
            "name": name,
            "number": int(number) if pd.notna(number) else None,
            "status": status,
            "headshot_url": headshot,
        }
    return {"name": None, "number": None, "status": "Identity unavailable", "headshot_url": None}


def lineup_for(personnel, evidence=None):
    """Project 11 distinct players or unresolved roles for a conventional personnel code."""
    evidence = evidence if evidence is not None else LineupEvidence(as_of="")
    positions = _slot_positions(personnel)
    used = set()
    selections = {
        slot: _selection(
            ({"name": name} for name in evidence.by_slot.get(slot, ())), evidence, used
        )
        for slot in positions
    }
    for slot, position in positions.items():
        if selections[slot]["name"] is None:
            official = [
                {"name": name}
                for chart_slot, names in evidence.by_slot.items()
                if chart_slot.rstrip("0123456789") == position
                for name in names
            ]
            candidates = (*official, *evidence.depth.get(position, ()))
            selections[slot] = _selection(candidates, evidence, used)
    return [
        {"slot": slot, "position": position, **selections[slot]}
        for slot, position in positions.items()
    ]
