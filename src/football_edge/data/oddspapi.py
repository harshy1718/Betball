"""Past bookmaker prices from OddsPapi (ADR 0033): Stake, Pinnacle and Bet365, every market.

OddsPapi keeps every price a bookmaker posted since January 2026. Two endpoints are used:

* `/v4/fixtures?tournamentId=<id>&statusId=2` lists a league's finished matches (since Aug 2024)
  in ONE call. This counts against the monthly quota (free plan: 250), so it is called once per
  league per run, logged in data/raw/oddspapi/quota.csv, and refused past MONTHLY_CAP.
* `/v4/historical-odds?fixtureId=..&bookmakers=..` returns a match's full price history. It is
  free (never counts) but needs 5 seconds between calls.

A match's history is 4-15 MB per bookmaker (every in-play tick), so it is NOT kept: each reply is
reduced on arrival to the opening and closing (last pre-kick-off) price of every non-player
outcome, a few KB, saved as data/raw/oddspapi/<LG>/<fixtureId>.json. The fixture lists are kept
unchanged. The key comes from the ODDSPAPI_KEY environment variable and is never written to disk
or printed.
"""

from __future__ import annotations

import csv
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

BASE = "https://api.oddspapi.io/v4"
KEY_ENV = "ODDSPAPI_KEY"
TOURNAMENTS = {"E0": 17, "SP1": 8, "I1": 23, "D1": 35, "F1": 34}
BOOKMAKERS = "stake"  # the user's book; ~4 MB a match (bet365 ~14 MB, pinnacle ~5 MB)
SINCE = pd.Timestamp("2026-01-01", tz="UTC")  # the provider's price history starts here
MONTHLY_CAP = 40  # counted calls per calendar month we allow ourselves (plan: 250)
STOP_AFTER_EMPTY = 20  # consecutive "no historical odds" replies before a league is abandoned
PAUSE_HISTORY = 5.5  # seconds between historical-odds calls (provider minimum: 5)
PAUSE_FIXTURES = 2.5  # provider minimum: 2


class OddsPapiError(RuntimeError):
    pass


def _key() -> str:
    k = os.environ.get(KEY_ENV, "").strip()
    if not k:
        raise OddsPapiError(f"set the {KEY_ENV} environment variable (see docs/odds.md)")
    return k


def _get(path: str, params: dict[str, Any], timeout: float = 60.0) -> Any:
    # keep commas literal: the provider does not decode %2C in the bookmakers list
    query = urllib.parse.urlencode({**params, "apiKey": _key()}, safe=",")
    req = urllib.request.Request(f"{BASE}/{path}?{query}", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # fixed https host
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:  # never echo the URL: it carries the key
        body = e.read().decode("utf-8", errors="replace")[:300]
        raise OddsPapiError(f"{path}: HTTP {e.code} {body}") from None
    except urllib.error.URLError as e:
        raise OddsPapiError(f"{path}: {e.reason}") from None
    except (TimeoutError, ConnectionError, http.client.HTTPException) as e:  # slow or cut off
        raise OddsPapiError(f"{path}: timed out or cut off ({type(e).__name__})") from None


# -- quota guard ------------------------------------------------------------------------------
def used_this_month(log: Path, now: pd.Timestamp | None = None) -> int:
    if not log.exists():
        return 0
    month = (now or pd.Timestamp.now(tz="UTC")).strftime("%Y-%m")
    with log.open(encoding="utf-8") as f:
        return sum(1 for r in csv.reader(f) if r and r[0].startswith(month))


def counted_call(log: Path, path: str, params: dict[str, Any], cap: int = MONTHLY_CAP) -> Any:
    """A call that counts against the monthly quota: refused once `cap` is reached."""
    used = used_this_month(log)
    if used >= cap:
        raise OddsPapiError(f"monthly cap reached ({used}/{cap} counted calls); try next month")
    out = _get(path, params)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([pd.Timestamp.now(tz="UTC").isoformat(), path,
                                params.get("tournamentId", "")])  # fmt: skip
    return out


# -- download ---------------------------------------------------------------------------------
def fixtures(raw: Path, league: str, max_age_days: float = 6.0) -> list[dict[str, Any]]:
    """A league's finished matches: the saved list, re-fetched (one counted call) only when it
    is missing or older than `max_age_days`."""
    path = raw / f"fixtures_{league}.json"
    age = (time.time() - path.stat().st_mtime) / 86400 if path.exists() else None
    if age is None or age > max_age_days:
        data = counted_call(raw / "quota.csv", "fixtures",
                            {"tournamentId": TOURNAMENTS[league], "statusId": 2})  # fmt: skip
        if not isinstance(data, list):
            raise OddsPapiError(f"fixtures {league}: unexpected reply")
        path.write_text(json.dumps(data), encoding="utf-8")
        time.sleep(PAUSE_FIXTURES)
    out: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return out


def wanted(fx: list[dict[str, Any]], since: pd.Timestamp = SINCE) -> list[dict[str, Any]]:
    """Finished matches since `since`, NEWEST FIRST: a bookmaker's stored history may start later
    than the provider's, so walking back in time lets a run of empty replies mark where it ends."""
    out = [f for f in fx if f.get("statusId") == 2 and pd.Timestamp(f["startTime"]) >= since]
    return sorted(out, key=lambda f: str(f["startTime"]), reverse=True)


def download(
    raw: Path, leagues: list[str] | None = None, max_age_days: float = 6.0, log: Any = print
) -> Iterator[str]:
    """Opening and closing prices for every finished match since SINCE (resumes; free calls only
    after the one counted fixtures call per league)."""
    for lg in leagues or list(TOURNAMENTS):
        folder = raw / lg
        folder.mkdir(parents=True, exist_ok=True)
        todo = [f for f in wanted(fixtures(raw, lg, max_age_days))
                if not (folder / f"{f['fixtureId']}.json").exists()]  # fmt: skip
        saved = failed = empty = run_empty = 0
        time.sleep(PAUSE_HISTORY)  # the per-endpoint clock also runs across leagues
        for i, f in enumerate(todo, 1):
            try:
                q = {"fixtureId": f["fixtureId"], "bookmakers": BOOKMAKERS}
                try:
                    data = _get("historical-odds", q)
                except OddsPapiError as e:
                    if "429" not in str(e) and "timed out" not in str(e):
                        raise
                    time.sleep(PAUSE_HISTORY * 2)  # rate limited or slow: wait, try once more
                    data = _get("historical-odds", q)
            except OddsPapiError as e:
                if "404" in str(e):
                    empty += 1
                    run_empty += 1
                    if run_empty >= STOP_AFTER_EMPTY:
                        log(f"  {lg}: {run_empty} matches in a row without prices (before "
                            f"{f['startTime'][:10]}); the stored history ends here")  # fmt: skip
                        break
                else:
                    failed += 1
                    log(f"  {lg} {f['fixtureId']}: {e}")
                time.sleep(PAUSE_HISTORY * 3 if "429" in str(e) else PAUSE_HISTORY)
                continue
            run_empty = 0
            ko = pd.Timestamp(f["startTime"])
            rows = [[r["book"], r["market_id"], r["outcome_id"], r["price"],
                     r["taken_at"].isoformat(), r["open"]]
                    for r in last_prices(data, ko) if r["player"] == "0"]  # fmt: skip
            keep = {"fixtureId": f["fixtureId"], "kickoff": f["startTime"],
                    "columns": ["book", "market_id", "outcome_id", "close", "close_at", "open"],
                    "rows": rows}  # fmt: skip
            (folder / f"{f['fixtureId']}.json").write_text(json.dumps(keep), encoding="utf-8")
            saved += 1
            if i % 50 == 0:
                log(f"  {lg}: {i}/{len(todo)}")
            time.sleep(PAUSE_HISTORY)
        have = len(list(folder.glob("*.json")))
        yield (f"{lg}: {saved} new, {empty} without prices, {failed} failed, "
               f"{have} matches with prices saved")  # fmt: skip


# -- reading ----------------------------------------------------------------------------------
def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s.replace("Z", "+00:00"))


def last_prices(data: dict[str, Any], kickoff: pd.Timestamp) -> list[dict[str, Any]]:
    """Per bookmaker x market x outcome x player: the last active price before kick-off
    (closing) and the first active price ever posted (opening)."""
    rows = []
    for bk, b in (data.get("bookmakers") or {}).items():
        book = bk.split("+")[0]
        for mid, m in (b.get("markets") or {}).items():
            for oid, o in (m.get("outcomes") or {}).items():
                for pid, hist in (o.get("players") or {}).items():
                    best = first = None
                    for h in hist or []:
                        if not h.get("active", True) or h.get("price") is None:
                            continue
                        t = _ts(str(h.get("createdAt")))
                        if t >= kickoff:
                            continue
                        if best is None or t > best[0]:
                            best = (t, float(h["price"]))
                        if first is None or t < first[0]:
                            first = (t, float(h["price"]))
                    if best is not None and first is not None:
                        rows.append({"book": book, "market_id": int(mid), "outcome_id": int(oid),
                                     "player": str(pid), "price": best[1], "taken_at": best[0],
                                     "open": first[1]})  # fmt: skip
    return rows


def read_prices(raw: Path) -> pd.DataFrame:
    """One row per match x bookmaker x market x outcome: opening and closing price."""
    out = []
    for lg in TOURNAMENTS:
        fx_path = raw / f"fixtures_{lg}.json"
        if not fx_path.exists():
            continue
        fx = {f["fixtureId"]: f for f in json.loads(fx_path.read_text(encoding="utf-8"))}
        for path in (raw / lg).glob("*.json"):
            keep = json.loads(path.read_text(encoding="utf-8"))
            f = fx.get(path.stem, {})
            for book, mid, oid, close, close_at, opn in keep.get("rows", []):
                out.append({"league": lg, "fixture_id": path.stem,
                            "kickoff": _ts(keep["kickoff"]),
                            "home": f.get("participant1Name"), "away": f.get("participant2Name"),
                            "book": book, "market_id": mid, "outcome_id": oid, "close": close,
                            "close_at": _ts(close_at), "open": opn})  # fmt: skip
    return pd.DataFrame(out)
