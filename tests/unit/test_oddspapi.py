"""ADR 0033: OddsPapi downloader, quota guard and closing prices."""

import json

import pandas as pd
import pytest

from football_edge.data import oddspapi as op


def test_quota_guard_refuses_past_the_cap(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(op, "_get", lambda path, params: calls.append(path) or [])
    log = tmp_path / "quota.csv"
    for _ in range(3):
        op.counted_call(log, "fixtures", {"tournamentId": 17}, cap=3)
    assert op.used_this_month(log) == 3
    with pytest.raises(op.OddsPapiError, match="cap reached"):
        op.counted_call(log, "fixtures", {"tournamentId": 17}, cap=3)
    assert len(calls) == 3


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv(op.KEY_ENV, raising=False)
    with pytest.raises(op.OddsPapiError, match="ODDSPAPI_KEY"):
        op._key()


def test_last_price_before_kickoff_only():
    ko = pd.Timestamp("2026-02-01T15:00:00Z")
    hist = [
        {"createdAt": "2026-02-01T15:05:00+00:00", "price": 9.0, "active": True},  # in-play
        {"createdAt": "2026-02-01T14:50:00+00:00", "price": 1.95, "active": True},
        {"createdAt": "2026-02-01T10:00:00+00:00", "price": 2.05, "active": True},
        {"createdAt": "2026-02-01T14:55:00+00:00", "price": 1.80, "active": False},
    ]
    data = {"fixtureId": "x", "bookmakers": {"stake+30": {"markets": {"104": {"outcomes": {
        "104": {"players": {"0": hist}}}}}}}}  # fmt: skip
    rows = op.last_prices(data, ko)
    assert rows == [
        {
            "book": "stake",
            "market_id": 104,
            "outcome_id": 104,
            "player": "0",
            "price": 1.95,
            "taken_at": pd.Timestamp("2026-02-01T14:50:00+00:00"),
            "open": 2.05,
        }
    ]


def test_download_uses_one_counted_call_per_league_and_resumes(tmp_path, monkeypatch):
    counted, free = [], []
    fx = [{"fixtureId": "a", "statusId": 2, "startTime": "2026-02-01T15:00:00Z"},
          {"fixtureId": "b", "statusId": 2, "startTime": "2025-12-01T15:00:00Z"},  # too old
          {"fixtureId": "c", "statusId": 2, "startTime": "2026-03-01T15:00:00Z"}]  # fmt: skip

    def fake_get(path, params):
        (counted if path == "fixtures" else free).append(params)
        if path == "fixtures":
            return fx
        hist = [{"createdAt": "2026-01-31T12:00:00Z", "price": 2.1, "active": True}]
        return {"fixtureId": params["fixtureId"], "bookmakers": {"stake": {"markets": {
            "104": {"outcomes": {"104": {"players": {"0": hist, "77": hist}}}}}}}}  # fmt: skip

    monkeypatch.setattr(op, "_get", fake_get)
    monkeypatch.setattr(op.time, "sleep", lambda s: None)
    lines = list(op.download(tmp_path, ["E0"], log=lambda *_: None))
    assert len(counted) == 1 and [p["fixtureId"] for p in free] == ["c", "a"]  # newest first
    assert "2 new" in lines[0]
    assert all(p["bookmakers"] == op.BOOKMAKERS for p in free)
    list(op.download(tmp_path, ["E0"], log=lambda *_: None))  # list is fresh, prices saved
    assert len(counted) == 1 and len(free) == 2
    saved = json.loads((tmp_path / "fixtures_E0.json").read_text())
    assert len(saved) == 3
    keep = json.loads((tmp_path / "E0" / "a.json").read_text())
    assert keep["rows"] == [["stake", 104, 104, 2.1, "2026-01-31T12:00:00+00:00", 2.1]]  # no props
    prices = op.read_prices(tmp_path)
    assert len(prices) == 2 and set(prices["close"]) == {2.1}


def test_bookmaker_commas_stay_literal(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_open(req, timeout):
        seen["url"] = req.full_url
        return Resp()

    monkeypatch.setenv(op.KEY_ENV, "k")
    monkeypatch.setattr(op.urllib.request, "urlopen", fake_open)
    op._get("historical-odds", {"fixtureId": "x", "bookmakers": "stake,pinnacle"})
    assert "bookmakers=stake,pinnacle" in seen["url"]


def test_stops_after_a_run_of_matches_without_prices(tmp_path, monkeypatch):
    fx = [{"fixtureId": f"m{i}", "statusId": 2, "startTime": "2026-02-01T15:00:00Z"}
          for i in range(30)]  # fmt: skip
    calls = []

    def fake_get(path, params):
        if path == "fixtures":
            return fx
        calls.append(1)
        raise op.OddsPapiError("historical-odds: HTTP 404 nothing")

    monkeypatch.setattr(op, "_get", fake_get)
    monkeypatch.setattr(op.time, "sleep", lambda s: None)
    lines = list(op.download(tmp_path, ["E0"], log=lambda *_: None))
    assert len(calls) == op.STOP_AFTER_EMPTY and "20 without prices" in lines[0]


def test_timeout_becomes_a_clean_error_without_the_key(monkeypatch):
    def slow_open(req, timeout):
        raise TimeoutError("The read operation timed out")

    monkeypatch.setenv(op.KEY_ENV, "secret-key")
    monkeypatch.setattr(op.urllib.request, "urlopen", slow_open)
    with pytest.raises(op.OddsPapiError, match="timed out") as e:
        op._get("historical-odds", {"fixtureId": "x"})
    assert "secret-key" not in str(e.value)
