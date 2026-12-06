"""Expected goals (xG) per match from understat.com (ADR 0032).

Understat publishes match xG for our five leagues from 2014/15. A league-season is one request:
the JSON endpoint `getLeagueData/<league>/<season>` (needs the X-Requested-With and Referer
headers), with the league page's embedded `datesData` as a fallback. The match list is saved
unchanged in data/raw/understat/<LG>_<season>.json; past seasons are downloaded once, the
current season is refreshed.

Team names differ from football-data's ("Manchester United" vs "Man United"), so they are matched
by fixture: same league, date within a day, same final score. Each Understat name takes the
name it matches most often in that league.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

BASE = "https://understat.com"
SLUGS = {"E0": "EPL", "I1": "Serie_A", "SP1": "La_liga", "D1": "Bundesliga", "F1": "Ligue_1"}
FIRST_SEASON = 2014
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")  # fmt: skip
_DATES_RE = re.compile(r"datesData\s*=\s*JSON\.parse\('(.*?)'\)", re.S)


class UnderstatError(RuntimeError):
    pass


class UnderstatDownError(UnderstatError):
    """The site answers with its maintenance page."""


# -- parsing ----------------------------------------------------------------------------------
def dates_from_json(text: str) -> list[dict[str, Any]]:
    """The match list from the getLeagueData response (a dict with 'dates', or a bare list)."""
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("dates", "datesData"):
            if isinstance(data.get(key), list):
                return list(data[key])
    raise UnderstatError("no match list ('dates') in the JSON response")


def dates_from_html(html: str) -> list[dict[str, Any]]:
    """The match list embedded in the league page: datesData = JSON.parse('<escaped>')."""
    m = _DATES_RE.search(html)
    if not m:
        raise UnderstatError("no datesData in the league page")
    raw = m.group(1).encode("utf-8").decode("unicode_escape")
    out = json.loads(raw)
    if not isinstance(out, list):
        raise UnderstatError("datesData is not a list")
    return out


def to_frame(dates: list[dict[str, Any]], league: str, season: int) -> pd.DataFrame:
    """Played matches only: league, season, date, Understat names, goals and xG."""
    rows = []
    for d in dates:
        if not d.get("isResult") or not d.get("xG"):
            continue
        try:
            rows.append({
                "league": league, "season": season,
                "date": pd.Timestamp(str(d["datetime"])[:10]),
                "us_home": str(d["h"]["title"]), "us_away": str(d["a"]["title"]),
                "hg": int(d["goals"]["h"]), "ag": int(d["goals"]["a"]),
                "HXG": float(d["xG"]["h"]), "AXG": float(d["xG"]["a"]),
            })  # fmt: skip
        except (KeyError, TypeError, ValueError):
            continue
    cols = ["league", "season", "date", "us_home", "us_away", "hg", "ag", "HXG", "AXG"]
    return pd.DataFrame(rows, columns=cols)


# -- download ---------------------------------------------------------------------------------
def _get(url: str, headers: dict[str, str], timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body: bytes = resp.read()
    return body.decode("utf-8", errors="replace")


def _down(text: str) -> None:
    if "come back soon" in text.lower():
        raise UnderstatDownError(
            "Understat is down for maintenance ('We will come back soon'); try later"
        )


def fetch_season(slug: str, season: int) -> list[dict[str, Any]]:
    """One league-season's match list: the JSON endpoint first, the league page if that fails."""
    page = f"{BASE}/league/{slug}/{season}"
    errors = []
    try:
        text = _get(f"{BASE}/getLeagueData/{slug}/{season}",
                    {"X-Requested-With": "XMLHttpRequest", "Referer": page,
                     "Accept": "application/json, text/javascript, */*; q=0.01"})  # fmt: skip
        _down(text)
        return dates_from_json(text)
    except UnderstatDownError:
        raise
    except (urllib.error.URLError, UnderstatError, ValueError) as e:
        errors.append(f"getLeagueData: {e}")
    try:
        html = _get(page, {"Accept": "text/html"})
        _down(html)
        return dates_from_html(html)
    except UnderstatDownError:
        raise
    except (urllib.error.URLError, UnderstatError, ValueError) as e:
        errors.append(f"league page: {e}")
    raise UnderstatError(f"{slug} {season}: " + "; ".join(errors))


def current_season(today: pd.Timestamp | None = None) -> int:
    t = today or pd.Timestamp.now()
    return int(t.year if t.month >= 7 else t.year - 1)


def download(
    raw_dir: Path,
    leagues: list[str] | None = None,
    first: int = FIRST_SEASON,
    last: int | None = None,
    force: bool = False,
    pause: float = 1.5,
) -> list[str]:
    """Save every league-season to raw_dir/<LG>_<season>.json. Past seasons are kept once
    downloaded (raw data is immutable); the current season is always refreshed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    now = current_season()
    last = now if last is None else last
    done = []
    for lg in leagues or list(SLUGS):
        for season in range(first, last + 1):
            path = raw_dir / f"{lg}_{season}.json"
            if path.exists() and season < now and not force:
                continue
            dates = fetch_season(SLUGS[lg], season)
            played = sum(1 for d in dates if d.get("isResult"))
            path.write_text(json.dumps(dates, ensure_ascii=False), encoding="utf-8")
            done.append(f"{lg} {season}: {len(dates)} matches, {played} played")
            time.sleep(pause)
    return done


def read_all(raw_dir: Path) -> pd.DataFrame:
    parts = []
    for path in sorted(raw_dir.glob("*_*.json")):
        lg, season = path.stem.rsplit("_", 1)
        if lg in SLUGS and season.isdigit():
            parts.append(to_frame(json.loads(path.read_text(encoding="utf-8")), lg, int(season)))
    if not parts:
        return to_frame([], "", 0)
    return pd.concat(parts, ignore_index=True)


# -- the worldfootballR archive (ADR 0032 amendment) ------------------------------------------
ARCHIVE_URL = ("https://github.com/JaseZiv/worldfootballR_data/releases/download/"
               "understat_shots/{slug}_shot_data.rds")  # fmt: skip


def download_archive(arch_dir: Path, force: bool = False) -> list[str]:
    """Save the archived Understat shot files (one .rds per league) unchanged, with sha256."""
    import hashlib

    arch_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for slug in SLUGS.values():
        path = arch_dir / f"{slug}_shot_data.rds"
        if path.exists() and not force:
            continue
        req = urllib.request.Request(ARCHIVE_URL.format(slug=slug), headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=300) as resp:  # fixed https host
            body: bytes = resp.read()
        path.write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        (arch_dir / f"{slug}_shot_data.rds.sha256").write_text(digest + "\n", encoding="utf-8")
        done.append(f"{slug}: {len(body) / 1e6:.1f} MB, sha256 {digest[:12]}")
    return done


def archive_matches(shots: pd.DataFrame, league: str) -> pd.DataFrame:
    """Match xG from archived shots: each side's shot xG summed, in the read_all() layout."""
    side = shots["h_a"] if "h_a" in shots else pd.Series(index=shots.index, dtype=object)
    if "home_away" in shots:
        side = side.fillna(shots["home_away"])
    s = shots.assign(side=side.to_numpy()).dropna(subset=["side"])
    keys = ["match_id", "season", "date", "home_team", "away_team", "home_goals", "away_goals"]
    g = s.groupby([*keys, "side"])["xG"].sum().unstack("side")
    g = g.reindex(columns=["h", "a"]).fillna(0.0).reset_index()
    out = pd.DataFrame({
        "league": league, "season": g["season"].astype(int),
        "date": pd.to_datetime(g["date"]).dt.normalize(),
        "us_home": g["home_team"].astype(str), "us_away": g["away_team"].astype(str),
        "hg": g["home_goals"].astype(int), "ag": g["away_goals"].astype(int),
        "HXG": g["h"].astype(float), "AXG": g["a"].astype(float),
    })  # fmt: skip
    return out


ARCHIVE_CSV = "matches.csv"  # match xG derived from the .rds shot files (same numbers)


def read_archive(arch_dir: Path) -> pd.DataFrame:
    """All archived leagues as matches: from the .rds shot files when present (needs the optional
    `pyreadr`), else from matches.csv, the same match xG derived from them."""
    if not any(arch_dir.glob("*.rds")):
        csv_path = arch_dir / ARCHIVE_CSV
        if not csv_path.exists():
            return to_frame([], "", 0)
        return pd.read_csv(csv_path, parse_dates=["date"])
    import pyreadr

    parts = []
    for lg, slug in SLUGS.items():
        path = arch_dir / f"{slug}_shot_data.rds"
        if path.exists():
            shots = next(iter(pyreadr.read_r(str(path)).values()))
            parts.append(archive_matches(shots, lg))
    return pd.concat(parts, ignore_index=True) if parts else to_frame([], "", 0)


def read_sources(raw_dir: Path) -> pd.DataFrame:
    """Every xG source we hold: live Understat downloads (raw_dir/understat) win over the
    archive (raw_dir/understat_archive) for the same league-season."""
    live = read_all(raw_dir / "understat")
    arch_dir = raw_dir / "understat_archive"
    arch = read_archive(arch_dir)
    if len(live) and len(arch):
        have = set(zip(live["league"], live["season"], strict=True))
        keep = [(lg, s) not in have for lg, s in zip(arch["league"], arch["season"], strict=True)]
        arch = arch[keep]
    return pd.concat([x for x in (live, arch) if len(x)] or [live], ignore_index=True)


# -- name matching and the xG table -----------------------------------------------------------
def name_map(us: pd.DataFrame, matches: pd.DataFrame, days: int = 1) -> dict[tuple[str, str], str]:
    """(league, Understat name) -> our name, by fixture votes: same league, date within `days`,
    same final score, and only when that fixture has exactly one candidate."""
    ours = matches.dropna(subset=["FTHG", "FTAG"])[["league", "date", "home", "away", "FTHG",
                                                   "FTAG"]].copy()  # fmt: skip
    ours["hg"], ours["ag"] = ours["FTHG"].astype(int), ours["FTAG"].astype(int)
    ours["day"] = pd.to_datetime(ours["date"]).dt.normalize()
    u = us.reset_index(drop=True).assign(uid=lambda x: x.index)
    j = u.merge(ours[["league", "day", "home", "away", "hg", "ag"]], on=["league", "hg", "ag"])
    j = j[(j["day"] - j["date"]).abs() <= pd.Timedelta(days=days)]
    j = j[j.groupby("uid")["uid"].transform("size") == 1]
    votes: dict[tuple[str, str], Counter[str]] = {}
    for lg, uh, ua, h, a in j[["league", "us_home", "us_away", "home", "away"]].itertuples(
        index=False
    ):
        votes.setdefault((lg, uh), Counter())[h] += 1
        votes.setdefault((lg, ua), Counter())[a] += 1
    return {k: c.most_common(1)[0][0] for k, c in votes.items()}


def xg_table(
    us: pd.DataFrame, matches: pd.DataFrame, last_season: int | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Our names, one row per (league, season, home, away) with HXG / AXG, and a coverage
    report (share of our played matches from FIRST_SEASON that got xG, unmatched names)."""
    names = name_map(us, matches)
    t = us.copy()
    t["home"] = [names.get((lg, n)) for lg, n in zip(t["league"], t["us_home"], strict=True)]
    t["away"] = [names.get((lg, n)) for lg, n in zip(t["league"], t["us_away"], strict=True)]
    unmatched = sorted({f"{lg}: {n}" for lg, n, h in zip(
        pd.concat([t["league"], t["league"]]), pd.concat([t["us_home"], t["us_away"]]),
        pd.concat([t["home"], t["away"]]), strict=True) if h is None})  # fmt: skip
    keys = ["league", "season", "home", "away"]
    t = t.dropna(subset=["home", "away"]).drop_duplicates(keys, keep=False)
    table = t[[*keys, "HXG", "AXG"]].reset_index(drop=True)
    played = matches.dropna(subset=["FTHG"])
    played = played[played["league"].isin(SLUGS) & (played["season"] >= FIRST_SEASON)]
    if last_season is not None:
        played = played[played["season"] <= last_season]
    hit = played.merge(table, on=keys, how="left")["HXG"].notna()
    by = hit.groupby(played["league"].to_numpy()).mean().round(4).to_dict()
    report = {"matches": len(played), "with_xg": int(hit.sum()),
              "coverage": float(hit.mean()) if len(hit) else 0.0,
              "by_league": by, "unmatched_names": unmatched}  # fmt: skip
    return table, report


def attach(matches: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """`matches` with HXG / AXG added (NaN where unknown), same rows in the same order."""
    keys = ["league", "season", "home", "away"]
    base = matches.drop(columns=["HXG", "AXG"], errors="ignore")
    out = base.merge(table, on=keys, how="left", validate="many_to_one")
    out.index = matches.index
    return out
