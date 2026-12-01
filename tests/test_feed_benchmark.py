import json

from playcall import feed_benchmark


def test_push_capture_deduplicates_and_keeps_key_at_subscription_origin(monkeypatch, tmp_path):
    message = {
        "payload": {
            "game": {"id": "test-match", "quarter": 1},
            "event": {
                "id": "push-123",
                "type": "play",
                "play_type": "rush",
                "clock": "10:00",
                "wall_clock": "2026-12-01T01:20:00Z",
            },
        }
    }
    calls = []

    class Response:
        def __init__(self, redirect):
            self.is_redirect = redirect
            self.status_code = 302 if redirect else 200
            self.headers = {"Location": "https://push.example/events"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_lines(self, chunk_size):
            assert chunk_size == 1
            yield b'{"heartbeat":{"interval":5000}}'
            yield json.dumps(message).encode()
            yield json.dumps(message).encode()

    def get(url, **options):
        calls.append((url, options))
        return Response(redirect=len(calls) == 1)

    monkeypatch.setattr(feed_benchmark.requests, "get", get)
    output = tmp_path / "push.jsonl"
    assert feed_benchmark.capture("test-key", "test-match", "trial", 5, output) == 1
    play = json.loads(output.read_text())
    assert play["call"] == "run"
    assert calls[0][1]["headers"] == {"x-api-key": "test-key"}
    assert "headers" not in calls[1][1]


def test_push_comparison_reports_lead_and_timing_only_estimate():
    anchor = {
        "period": 1,
        "clock": "10:00",
        "call": "run",
        "wall_clock": "2026-12-01T01:20:00Z",
        "received_at": "2026-12-01T01:20:45Z",
    }
    ledger = {
        "feed_arrivals": {"anchor": anchor},
        "excluded": {
            "next": {
                "anchor": "anchor",
                "captured_at": "2026-12-01T01:20:46Z",
                "actual": {"wall_clock": "2026-12-01T01:20:40Z"},
            }
        },
    }
    pushed = {**anchor, "received_at": "2026-12-01T01:20:10Z"}
    report = feed_benchmark.compare(ledger, [pushed])
    assert report["paired_plays"] == 1
    assert report["median_push_lead_seconds"] == 35
    assert report["recorded_before_espn_play_timestamp"] == 0
    assert report["estimated_before_espn_play_timestamp_with_push"] == 1
    assert feed_benchmark.compare(ledger, [pushed, pushed])["paired_plays"] == 0
