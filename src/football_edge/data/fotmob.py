"""Match xG from FotMob (Opta) public pages (ADR 0032, second amendment).

FotMob's JSON API answers 404 to plain requests, but its public pages carry the same data in the
Next.js `__NEXT_DATA__` script:

* the league fixtures page `/leagues/<id>/fixtures/<slug>?season=YYYY-YYYY` lists every match
  of a season (id, teams, kick-off, finished, score);
* the match page `/match/<id>` has each side's full-match xG (stats > Periods > All > key
  `expected_goals`).

One small JSON per finished match is kept in data/raw/fotmob/<LG>_<season>/<id>.json: the fields
we use, exactly as FotMob gives them (a match page is ~1 MB of HTML, so the page itself is not
kept). Runs resume: a match already saved is skipped.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

BASE = "https://www.fotmob.com"
LEAGUES = {  # our code -> (FotMob league id, URL slug)
    "E0": (47, "premier-league"),
    "I1": (55, "serie"),
    "SP1": (87, "laliga"),
    "D1": (54, "bundesliga"),
    "F1": (53, "ligue-1"),
}
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")  # fmt: skip
_NEXT = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


class FotMobError(RuntimeError):
    pass


def _get(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # fixed https host
        body: bytes = resp.read()
    return body.decode("utf-8", errors="replace")


def page_props(html: str) -> dict[str, Any]:
    m = _NEXT.search(html)
    if not m:
        raise FotMobError("no __NEXT_DATA__ in the page")
    props = json.loads(m.group(1)).get("props", {}).get("pageProps")
    if not isinstance(props, dict):
        raise FotMobError("no pageProps in __NEXT_DATA__")
    return props


# -- parsing ----------------------------------------------------------------------------------
def fixtures(props: dict[str, Any]) -> list[dict[str, Any]]:
    """The season's matches from a league fixtures page: id, teams, kick-off, finished."""
    out = []
    for m in ((props.get("fixtures") or {}).get("allMatches")) or []:
        st = m.get("status") or {}
        out.append({
            "id": str(m.get("id")), "home": (m.get("home") or {}).get("name"),
            "away": (m.get("away") or {}).get("name"), "utc": st.get("utcTime"),
            "finished": bool(st.get("finished")) and not st.get("cancelled"),
        })  # fmt: skip
    return out


def _find_xg(stats: Any) -> tuple[float, float] | None:
    """The full-match xG pair: Periods > All > ... > key 'expected_goals' with values."""
    if isinstance(stats, dict):
        if stats.get("key") == "expected_goals" and isinstance(stats.get("stats"), list):
            raw = stats.get("rawStats") or []
            vals = [r.get("value") if isinstance(r, dict) else None for r in raw]
            if len(vals) == 2 and vals[0] is not None and vals[1] is not None:
                return float(vals[0]), float(vals[1])
            s = stats["stats"]
            if len(s) == 2 and None not in s:
                try:
                    return float(s[0]), float(s[1])
                except (TypeError, ValueError):
                    pass
        for v in stats.values():
            got = _find_xg(v)
            if got is not None:
                return got
    elif isinstance(stats, list):
        for v in stats:
            got = _find_xg(v)
            if got is not None:
                return got
    return None


def match_record(props: dict[str, Any]) -> dict[str, Any]:
    """The fields we keep from a match page (xG None when FotMob has none for the match)."""
    g = props.get("general") or {}
    teams = (props.get("header") or {}).get("teams") or [{}, {}]
    periods = ((props.get("content") or {}).get("stats") or {}).get("Periods") or {}
    xg = _find_xg(periods.get("All")) if periods else None
    return {
        "id": str(g.get("matchId")), "utc": g.get("matchTimeUTCDate"),
        "home": (g.get("homeTeam") or {}).get("name"),
        "away": (g.get("awayTeam") or {}).get("name"),
        "hg": teams[0].get("score"), "ag": teams[1].get("score") if len(teams) > 1 else None,
        "finished": bool(g.get("finished")), "coverage": g.get("coverageLevel"),
        "xg_home": xg[0] if xg else None, "xg_away": xg[1] if xg else None,
    }  # fmt: skip


# -- download ---------------------------------------------------------------------------------
def _recent(utc: Any, days: float) -> bool:
    """True when the kick-off was less than `days` ago (or its time is unknown)."""
    t = pd.to_datetime(utc, utc=True, errors="coerce")
    return bool(pd.isna(t) or pd.Timestamp.now(tz="UTC") - t < pd.Timedelta(days=days))


def season_label(season: int) -> str:
    return f"{season}-{season + 1}"


def fixture_list(league: str, season: int) -> list[dict[str, Any]]:
    lid, slug = LEAGUES[league]
    url = f"{BASE}/leagues/{lid}/fixtures/{slug}?season={season_label(season)}"
    return fixtures(page_props(_get(url)))


def download(
    raw_dir: Path,
    seasons: list[int],
    leagues: list[str] | None = None,
    pause: float = 1.0,
    log: Any = print,
) -> Iterator[str]:
    """Save every finished match of the given seasons (resumes; yields one line per season)."""
    for lg in leagues or list(LEAGUES):
        for season in seasons:
            folder = raw_dir / f"{lg}_{season}"
            folder.mkdir(parents=True, exist_ok=True)
            todo = [f for f in fixture_list(lg, season)
                    if f["finished"] and not (folder / f"{f['id']}.json").exists()]  # fmt: skip
            time.sleep(pause)
            saved = failed = 0
            for i, f in enumerate(todo, 1):
                try:
                    rec = match_record(page_props(_get(f"{BASE}/match/{f['id']}")))
                except (urllib.error.URLError, FotMobError, ValueError, TimeoutError) as e:
                    failed += 1
                    log(f"  {lg} {season} match {f['id']}: {e}")
                    time.sleep(pause * 3)
                    continue
                fresh = _recent(rec.get("utc"), days=3)
                if rec["finished"] and not (fresh and rec["xg_home"] is None):  # xG may come later
                    (folder / f"{f['id']}.json").write_text(json.dumps(rec), encoding="utf-8")
                    saved += 1
                if i % 50 == 0:
                    log(f"  {lg} {season}: {i}/{len(todo)}")
                time.sleep(pause)
            have = len(list(folder.glob("*.json")))
            yield f"{lg} {season}: {saved} new, {failed} failed, {have} saved in total"


def read_all(raw_dir: Path) -> pd.DataFrame:
    """Every saved match with xG, in the understat.read_all() layout (FotMob names)."""
    rows = []
    for folder in sorted(p for p in raw_dir.glob("*_*") if p.is_dir()):
        lg, season = folder.name.rsplit("_", 1)
        if lg not in LEAGUES or not season.isdigit():
            continue
        for path in folder.glob("*.json"):
            r = json.loads(path.read_text(encoding="utf-8"))
            if r.get("xg_home") is None or r.get("hg") is None:
                continue
            rows.append({
                "league": lg, "season": int(season),
                "date": pd.Timestamp(str(r["utc"])[:10]),
                "us_home": str(r["home"]), "us_away": str(r["away"]),
                "hg": int(r["hg"]), "ag": int(r["ag"]),
                "HXG": float(r["xg_home"]), "AXG": float(r["xg_away"]),
            })  # fmt: skip
    cols = ["league", "season", "date", "us_home", "us_away", "hg", "ag", "HXG", "AXG"]
    return pd.DataFrame(rows, columns=cols)
