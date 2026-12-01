"""Capture Sportradar Push Events and compare first arrivals with the ESPN ledger."""

import argparse
import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import monotonic
from urllib.parse import urljoin, urlsplit
from uuid import UUID

import requests

PUSH_ROOT = "https://api.sportradar.com/nfl/official"
CALLS = {"rush": "run", "run": "run", "pass": "pass", "sack": "pass"}


def _timestamp(value):
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return stamp if stamp.utcoffset() is not None else None


def _play(message, match, received_at):
    payload = message.get("payload") or {}
    game = payload.get("game") or {}
    play = payload.get("event") or {}
    call = CALLS.get(play.get("play_type"))
    if game.get("id") != match or play.get("type") != "play" or not call or not play.get("id"):
        return None
    if (message.get("metadata") or {}).get("operation") == "delete":
        return None
    if not _timestamp(play.get("wall_clock")) or not play.get("clock") or not game.get("quarter"):
        return None
    return {
        "id": play["id"],
        "received_at": received_at,
        "wall_clock": play["wall_clock"],
        "period": game["quarter"],
        "clock": play["clock"],
        "call": call,
    }


def capture(api_key, match, access, seconds, output):
    """Record first receipt of each usable play during a bounded live sample."""
    url = f"{PUSH_ROOT}/{access}/stream/en/events/subscribe"
    deadline = monotonic() + seconds
    seen = set()
    with (
        Path(output).open("x", encoding="utf-8") as stream,
        requests.get(
            url,
            params={"match": match},
            headers={"x-api-key": api_key},
            allow_redirects=False,
            stream=True,
            timeout=(5, 12),
        ) as subscription,
    ):
        if subscription.is_redirect:
            target = urljoin(url, subscription.headers["Location"])
            if urlsplit(target).scheme != "https":
                raise ValueError("Push subscription returned a non-HTTPS redirect.")
            response = requests.get(target, stream=True, timeout=(5, 12))
        else:
            response = subscription
        with response:
            if response.status_code != 200:
                raise ValueError(f"Push subscription returned HTTP {response.status_code}.")
            for line in response.iter_lines(chunk_size=1):
                received = datetime.now(UTC)
                if monotonic() >= deadline:
                    break
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                play = _play(message, match, received.isoformat())
                if play and play["id"] not in seen:
                    seen.add(play["id"])
                    stream.write(json.dumps(play) + "\n")
                    stream.flush()
    return len(seen)


def _play_key(row):
    return row["period"], row["clock"], row["call"]


def compare(ledger, pushed):
    """Pair unique play identities and estimate timing headroom using archived captures."""
    espn = defaultdict(list)
    push = defaultdict(list)
    for play_id, row in ledger.get("feed_arrivals", {}).items():
        espn[_play_key(row)].append((play_id, row))
    for row in pushed:
        push[_play_key(row)].append(row)
    leads = {}
    for key in espn.keys() & push.keys():
        if len(espn[key]) != 1 or len(push[key]) != 1:
            continue
        play_id, a = espn[key][0]
        b = push[key][0]
        a_clock, b_clock = _timestamp(a["wall_clock"]), _timestamp(b["wall_clock"])
        a_arrival, b_arrival = _timestamp(a["received_at"]), _timestamp(b["received_at"])
        if (
            all((a_clock, b_clock, a_arrival, b_arrival))
            and abs((a_clock - b_clock).total_seconds()) <= 5
        ):
            leads[play_id] = (a_arrival - b_arrival).total_seconds()
    timed = on_time_espn = on_time_push = 0
    for entry in (*ledger.get("matched", {}).values(), *ledger.get("excluded", {}).values()):
        lead = leads.get(entry.get("anchor"))
        saved = _timestamp(entry.get("captured_at"))
        snap = _timestamp(entry["actual"].get("wall_clock"))
        if lead is None or saved is None or snap is None:
            continue
        observed_margin = (saved - snap).total_seconds()
        timed += 1
        on_time_espn += observed_margin < 0
        on_time_push += observed_margin < lead
    return {
        "paired_plays": len(leads),
        "push_arrived_first": sum(value > 0 for value in leads.values()),
        "median_push_lead_seconds": median(leads.values()) if leads else None,
        "forecast_attempts_with_measured_anchor": timed,
        "recorded_before_espn_play_timestamp": on_time_espn,
        "estimated_before_espn_play_timestamp_with_push": on_time_push,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    live = commands.add_parser("capture")
    live.add_argument("--match", type=UUID, required=True, help="Sportradar schedule game ID.")
    live.add_argument("--access", choices=("trial", "production"), default="trial")
    live.add_argument("--seconds", type=int, default=4 * 3600)
    live.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("compare")
    report.add_argument("--ledger", type=Path, required=True)
    report.add_argument("--push", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "capture":
        key = os.environ.get("SPORTRADAR_API_KEY")
        if not key:
            parser.error("Set SPORTRADAR_API_KEY to a key with NFL Push Events access.")
        if args.seconds < 1:
            parser.error("--seconds must be positive.")
        try:
            count = capture(key, str(args.match), args.access, args.seconds, args.output)
        except requests.RequestException:
            parser.exit(
                1,
                "Push stream disconnected or could not be opened. Flushed rows remain available.\n",
            )
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        print(f"Captured {count} distinct plays.")
    else:
        ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
        pushed = [json.loads(line) for line in args.push.read_text(encoding="utf-8").splitlines()]
        print(json.dumps(compare(ledger, pushed), indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
