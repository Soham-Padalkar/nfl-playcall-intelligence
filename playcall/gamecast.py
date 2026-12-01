"""Read-only ESPN Gamecast adapter for the dashboard."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import requests

ESPN_ROOT = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
TARGET_EVENT_ID = "401873084"
RUN_TYPES = {"rush", "rushing touchdown"}
PASS_TYPES = {
    "pass",
    "pass completion",
    "pass reception",
    "pass incompletion",
    "passing touchdown",
    "pass touchdown",
    "sack",
    "sack opp fumble recovery",
    "pass interception",
    "pass interception return",
    "interception",
    "interception return",
    "interception return touchdown",
}
FUMBLE_TYPES = {
    "fumble recovery (own)",
    "fumble recovery (opponent)",
    "fumble return touchdown",
    "fumble",
}
STATE_BREAKS = {"end period", "end of half", "end of regulation", "end of game"}
SPOT = re.compile(r"([A-Z]+)\s*(\d{1,2})|(?:MIDFIELD|50)", re.I)
RUN_DIRECTION = re.compile(r"\b(?:up the (middle)|(left|right) (?:end|guard|tackle))\b", re.I)
PASS_TARGET = re.compile(r"\bpass (?:incomplete )?(short|deep) (left|middle|right)\b", re.I)
SCREEN_PASS = re.compile(r"\bscreen pass\b|\bpass (?:incomplete )?on (?:a |the )?screen\b", re.I)
ISO_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)"
)


class GamecastError(RuntimeError):
    """The source could not supply a valid snapshot of the requested game."""


@dataclass(frozen=True)
class Situation:
    possession: str | None = None
    down: int | None = None
    distance: int | None = None
    yardline_100: int | None = None
    spot: str | None = None

    @property
    def complete(self):
        return all(
            value is not None
            for value in (self.possession, self.down, self.distance, self.yardline_100)
        )


@dataclass(frozen=True)
class Play:
    id: str
    drive_id: str
    team: str | None
    period: int | None
    clock: str | None
    kind: str
    call: str | None
    text: str
    yards: int | None
    before: Situation
    after: Situation
    away_score: int | None
    home_score: int | None
    scoring: bool
    turnover: bool
    penalty: bool
    wall_clock: str | None = None
    concept: str | None = None


@dataclass(frozen=True)
class Drive:
    id: str
    team: str | None
    description: str
    result: str | None
    plays: tuple[Play, ...]


@dataclass(frozen=True)
class GameSnapshot(Situation):
    event_id: str = ""
    phase: str = ""
    status: str = ""
    starts_at: str | None = None
    fetched_at: str = ""
    period: int | None = None
    clock: str | None = None
    away: str = ""
    home: str = ""
    away_id: str = ""
    home_id: str = ""
    away_score: int | None = None
    home_score: int | None = None
    drives: tuple[Drive, ...] = ()
    current_drive: Drive | None = None
    prior_drives: tuple[Drive, ...] = ()
    plays: tuple[Play, ...] = ()
    opening_plays: tuple[Play, ...] = ()
    recent_calls: tuple[str, ...] = ()
    source_url: str = ""
    state_source: str | None = None
    opening_drive: Drive | None = None


def _record(value):
    return value if isinstance(value, dict) else {}


def _records(values):
    return (
        [value for value in values if isinstance(value, dict)] if isinstance(values, list) else []
    )


def _number(value, minimum=None, maximum=None):
    if type(value) is int:
        result = value
    elif isinstance(value, str) and re.fullmatch(r"-?\d{1,9}", value):
        result = int(value)
    else:
        return None
    if (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        return None
    return result


def _identifier(value):
    return str(value) if isinstance(value, str) or type(value) is int else ""


def _clock(value):
    if isinstance(value, str) and re.fullmatch(r"\d{1,2}:[0-5]\d", value):
        return value
    return None


def _wall_clock(raw):
    for value in (raw.get("wallclock"), raw.get("wallClock")):
        if isinstance(value, str) and ISO_TIMESTAMP.fullmatch(value):
            try:
                datetime.fromisoformat(value)
            except ValueError:
                continue
            return value
    return None


def _sequence(play):
    sequence = _number(play.get("sequenceNumber"), 0)
    return sequence if sequence is not None else float("inf")


def _spot(raw, possession, teams):
    value = raw.get("possessionText") or raw.get("downDistanceText") or ""
    value = str(value).upper().rsplit(" AT ", 1)[-1]
    match = SPOT.fullmatch(value.strip())
    if match:
        side, yard = match.groups()
        if side is None or yard == "50":
            return "50", 50
        distance = _number(yard, 1, 49)
        if side in teams.values() and distance is not None:
            yards_to_goal = (
                (100 - distance if side == possession else distance) if possession else None
            )
            return f"{side} {distance}", yards_to_goal
    yards_to_goal = _number(raw.get("yardsToEndzone"), 1, 99)
    if possession and yards_to_goal is not None:
        opponent = next(team for team in teams.values() if team != possession)
        if yards_to_goal == 50:
            return "50", 50
        side = possession if yards_to_goal > 50 else opponent
        return f"{side} {min(yards_to_goal, 100 - yards_to_goal)}", yards_to_goal
    return None, None


def _normalize_situation(raw, teams):
    raw = _record(raw)
    possession_id = _identifier(
        raw.get("possession") or raw.get("possessionTeamId") or _record(raw.get("team")).get("id")
    )
    possession = teams.get(possession_id)
    down = _number(raw.get("down"), 1, 4)
    distance = _number(raw.get("distance"), 1, 99) if down is not None else None
    spot, yardline_100 = _spot(raw, possession, teams) if down is not None else (None, None)
    return Situation(possession, down, distance, yardline_100, spot)


def _call(kind, text, penalty):
    if penalty or re.search(r"\b(?:no play|kneels?|spikes?)\b", text, re.I):
        return None
    kind = kind.lower()
    if kind in PASS_TYPES:
        return "pass"
    if kind in RUN_TYPES:
        return "run"
    # A fumble can override ESPN's type for the underlying snap.
    if kind in FUMBLE_TYPES and "aborted" not in text.lower():
        action = re.split(r"\bfumbles?\b", text, maxsplit=1, flags=re.I)[0]
        if re.search(r"\b(?:pass|sacked)\b", action, re.I):
            return "pass"
        if re.search(
            r"\b(?:scrambles?|up the middle|(?:left|right) (?:end|guard|tackle))\b", action, re.I
        ):
            return "run"
    return None


def _concept(call, kind, text):
    # Isolate the initial action from returns, fumbles, and appended penalties.
    action = re.split(r"\b(?:fumbles?|intercepted by|penalty)\b", text, maxsplit=1, flags=re.I)[0]
    if call == "run" and not re.search(r"\bscrambl\w*\b", action, re.I):
        match = RUN_DIRECTION.search(action)
        if match:
            return f"{(match[1] or match[2]).title()} run"
    if (
        call == "pass"
        and not kind.casefold().startswith("sack")
        and not re.search(r"\bsacked\b", action, re.I)
    ):
        if SCREEN_PASS.search(action):
            return "Screen pass"
        match = PASS_TARGET.search(action)
        if match:
            return f"{match[1].title()} pass {match[2].lower()}"
    return None


def _parse_play(raw, drive_id, teams):
    before = _normalize_situation(raw.get("start"), teams)
    after = _normalize_situation(raw.get("end"), teams)
    kind = str(_record(raw.get("type")).get("text") or "Play")
    text = str(raw.get("text") or "")
    penalty = raw.get("isPenalty") is True or kind.casefold() == "penalty"
    call = _call(kind, text, penalty) if before.complete else None
    return Play(
        id=_identifier(raw.get("id")),
        drive_id=drive_id,
        team=before.possession,
        period=_number(_record(raw.get("period")).get("number"), 1),
        clock=_clock(_record(raw.get("clock")).get("displayValue")),
        kind=kind,
        call=call,
        text=text,
        yards=_number(raw.get("statYardage")),
        before=before,
        after=after,
        away_score=_number(raw.get("awayScore"), 0),
        home_score=_number(raw.get("homeScore"), 0),
        scoring=raw.get("scoringPlay") is True,
        turnover=raw.get("isTurnover") is True,
        penalty=penalty,
        wall_clock=_wall_clock(raw),
        concept=_concept(call, kind, text),
    )


def _parse_drives(raw, teams):
    raw = _record(raw)
    current = _record(raw.get("current"))
    current_id = _identifier(current.get("id"))
    drive_rows = {}
    plays_by_drive = {}
    for row in [*_records(raw.get("previous")), current]:
        drive_id = _identifier(row.get("id"))
        if not drive_id:
            continue
        drive_rows[drive_id] = {**drive_rows.get(drive_id, {}), **row}
        rows = plays_by_drive.setdefault(drive_id, {})
        for play in _records(row.get("plays")):
            play_id = _identifier(play.get("id"))
            if play_id:
                rows[play_id] = play
    drives = []
    seen = set()
    for drive_id, row in drive_rows.items():
        ordered = sorted(plays_by_drive[drive_id].values(), key=_sequence)
        plays = tuple(
            _parse_play(play, drive_id, teams)
            for play in ordered
            if _identifier(play["id"]) not in seen
        )
        seen.update(play.id for play in plays)
        team = teams.get(_identifier(_record(row.get("team")).get("id"))) or next(
            (play.team for play in plays if play.before.complete), None
        )
        result = row.get("displayResult") or row.get("result")
        drives.append(Drive(drive_id, team, str(row.get("description") or ""), result, plays))
    return tuple(drives), next((drive for drive in drives if drive.id == current_id), None)


def _status_phase(status):
    kind = _record(status.get("type"))
    state = _identifier(kind.get("state"))
    name = str(kind.get("name") or "")
    if kind.get("completed") is True:
        return "final"
    if any(word in name for word in ("POSTPONED", "CANCELED", "CANCELLED", "SUSPENDED")):
        return "other"
    return {"pre": "pregame", "in": "live"}.get(state, "other")


def _usable_last_play(last):
    return last and not last.scoring and last.kind.lower() not in STATE_BREAKS


def _live_state(competition, summary_situation, board, teams, last):
    partial = None
    for source, situation in (
        ("scoreboard", board.get("situation")),
        ("summary", summary_situation or competition.get("situation")),
    ):
        situation = _record(situation)
        if situation:
            reported_play = _identifier(_record(situation.get("lastPlay")).get("id"))
            if reported_play and (last is None or reported_play != last.id):
                # Possession and play history from different snapshots cannot be combined.
                return Situation(), None
            state = _normalize_situation(situation, teams)
            if state.complete:
                return state, source
            if partial is None:
                partial = state, source
    if partial is not None:
        return partial
    if _usable_last_play(last) and last.after.complete:
        return last.after, "last_play"
    return Situation(), None


def parse_gamecast(
    payload, event_id, expected_away, expected_home, *, situation=None, fetched_at=None
):
    """Normalize one summary response and optional scoreboard competition."""
    payload = _record(payload)
    competition = next(
        (
            row
            for row in _records(_record(payload.get("header")).get("competitions"))
            if _identifier(row.get("id")) == str(event_id)
        ),
        None,
    )
    if competition is None:
        raise GamecastError(f"ESPN did not return event {event_id}.")

    competitors = {
        _identifier(row.get("homeAway")): row for row in _records(competition.get("competitors"))
    }
    away_row, home_row = (_record(competitors.get(side)) for side in ("away", "home"))
    away_team, home_team = (_record(row.get("team")) for row in (away_row, home_row))
    away, home = (team.get("abbreviation") for team in (away_team, home_team))
    away_id, home_id = (_identifier(team.get("id")) for team in (away_team, home_team))
    if (
        (away, home) != (expected_away, expected_home)
        or not away_id
        or not home_id
        or away_id == home_id
    ):
        raise GamecastError(
            f"ESPN event {event_id} does not match {expected_away} at {expected_home}."
        )

    teams = {away_id: away, home_id: home}
    status = _record(competition.get("status"))
    phase = _status_phase(status)
    status_type = _record(status.get("type"))
    drives, current = _parse_drives(payload.get("drives"), teams)
    plays = tuple(play for drive in drives for play in drive.plays)
    last = plays[-1] if plays else None
    board = _record(situation)
    board_status = _record(board.get("status"))
    if _identifier(board.get("id")) != str(event_id) or _status_phase(board_status) != phase:
        board, board_status = {}, {}
    status_name = str(
        _record(board_status.get("type")).get("name") or status_type.get("name") or ""
    )
    in_break = status_name in {"STATUS_HALFTIME", "STATUS_END_PERIOD", "STATUS_DELAYED"}
    state, state_source = (
        _live_state(competition, payload.get("situation"), board, teams, last)
        if phase == "live" and not in_break
        else (Situation(), None)
    )
    opening = next(
        (
            drive
            for drive in drives
            if drive.team == away
            and any(
                (play.team == away and play.before.down is not None)
                or (
                    play.kind.lower() == "kickoff"
                    and play.after.possession == away
                    and play.after.complete
                )
                for play in drive.plays
            )
        ),
        None,
    )
    # ESPN sometimes retains the current drive in previous when it is also present as current.
    if phase != "live":
        current = None
    period = _number(board_status.get("period") or status.get("period"), 1)
    clock = _clock(board_status.get("displayClock") or status.get("displayClock"))
    if phase in {"live", "final"} and last is not None:
        period = period or last.period
        clock = clock or last.clock

    return GameSnapshot(
        event_id=str(event_id),
        phase=phase,
        status=str(
            status_type.get("shortDetail") or status_type.get("description") or "Status unavailable"
        ),
        starts_at=_identifier(competition.get("date")) or None,
        fetched_at=fetched_at or datetime.now(UTC).isoformat(timespec="microseconds"),
        period=period,
        clock=clock,
        away=away,
        home=home,
        away_id=away_id,
        home_id=home_id,
        away_score=_number(away_row.get("score"), 0),
        home_score=_number(home_row.get("score"), 0),
        possession=state.possession,
        down=state.down,
        distance=state.distance,
        yardline_100=state.yardline_100,
        spot=state.spot,
        drives=drives,
        current_drive=current,
        prior_drives=tuple(drive for drive in drives if drive != current),
        plays=plays,
        opening_drive=opening,
        opening_plays=tuple(play for play in opening.plays if play.team == away and play.call)
        if opening
        else (),
        recent_calls=tuple(play.call for play in plays if play.team == away and play.call)[-3:],
        source_url=f"https://www.espn.com/nfl/game/_/gameId/{event_id}",
        state_source=state_source,
    )


def _get_json(path, params):
    try:
        response = requests.get(f"{ESPN_ROOT}/{path}", params=params, timeout=7)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise GamecastError(f"ESPN {path} data unavailable: {exc}") from exc


def _scoreboard(date):
    try:
        return _get_json("scoreboard", {"dates": date})
    except GamecastError:
        return {}


def load_gamecast(
    event_id=TARGET_EVENT_ID, expected_away="ATL", expected_home="MIN", game_date=None
):
    """Fetch and reconcile ESPN summary and scoreboard data."""
    if game_date:
        with ThreadPoolExecutor(max_workers=1) as pool:
            scoreboard = pool.submit(_scoreboard, game_date.replace("-", ""))
            payload = _get_json("summary", {"event": event_id})
            board = scoreboard.result()
    else:
        payload = _get_json("summary", {"event": event_id})
        board = {}
    snapshot = parse_gamecast(payload, event_id, expected_away, expected_home)
    if snapshot.phase != "live" or not snapshot.starts_at:
        return snapshot
    if game_date is None:
        try:
            date = datetime.fromisoformat(snapshot.starts_at).strftime("%Y%m%d")
        except ValueError:
            return snapshot
        board = _scoreboard(date)
    competition = next(
        (
            competition
            for event in _records(_record(board).get("events"))
            if _identifier(event.get("id")) == str(event_id)
            for competition in _records(event.get("competitions"))
            if _identifier(competition.get("id")) == str(event_id)
        ),
        None,
    )
    if competition is None:
        return snapshot
    return parse_gamecast(payload, event_id, expected_away, expected_home, situation=competition)
