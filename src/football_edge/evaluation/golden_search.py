"""Golden bars on the xG model (docs/adr/0033-golden-bars-on-xg-model.md).

Calibrated chances, windows from 50% up, all leagues and each league, match winner and
over/under 2.5. Part A: best search window tested on the unseen seasons (proof). Part B: windows
that made money in both periods, with a 200-shuffle luck control. Part C: 2026/27 so far.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from football_edge.evaluation import bar_by_league, window_both
from football_edge.evaluation import window_search as ws

DISCOVERY = (2019, 2022)
LO_MIN = 0.50
SHUFFLES = 200
LUCK_MAX = 0.05  # group passes when shuffles reach the real count in at most 5% of them
MARKETS = {"1x2": "Match winner", "ou25": "Over/under 2.5"}


def _groups(m: pd.DataFrame) -> dict[str, str | None]:
    return window_both.leagues_in(m)


def _roi(c: pd.DataFrame) -> float:
    return float(c["profit"].sum() / c["stake"].sum()) if len(c) else float("nan")


def part_c(m26: pd.DataFrame | None, market: str, league: str | None, lo: float, hi: float
           ) -> dict[str, Any]:  # fmt: skip
    if m26 is None or m26.empty:
        return {"bets": 0, "roi": float("nan")}
    sub = m26 if league is None else m26[m26["league"] == league]
    c = ws._in(ws.candidates(sub, market), lo, hi)
    return {"bets": len(c), "roi": _roi(c), "won": float(c["won"].mean()) if len(c) else np.nan}


WIDE = {"lo_min": 0.40, "lo_max": 0.98, "max_width": 1.00, "min_bets": 50}  # amendment 1


def run(m: pd.DataFrame, m26: pd.DataFrame | None, shuffles: int = SHUFFLES, seed: int = 0,
        wide: bool = False) -> tuple[str, dict[str, Any]]:  # fmt: skip
    old = (ws.DISCOVERY, ws.LO_MIN, ws.LO_MAX, ws.MAX_WIDTH, bar_by_league.LEVEL,
           bar_by_league.MIN_BETS, window_both.NEED)  # fmt: skip
    groups = _groups(m)
    n_search = len(MARKETS) * len(groups)
    ws.DISCOVERY, ws.LO_MIN = DISCOVERY, LO_MIN
    bar_by_league.LEVEL = 1 - 0.05 / n_search
    if wide:
        ws.LO_MIN, ws.LO_MAX, ws.MAX_WIDTH = WIDE["lo_min"], WIDE["lo_max"], WIDE["max_width"]
        n_min = int(WIDE["min_bets"])
        bar_by_league.MIN_BETS = n_min
        window_both.NEED = (n_min, n_min)
    try:
        return _run(m, m26, groups, n_search, shuffles, seed, wide)
    finally:
        (ws.DISCOVERY, ws.LO_MIN, ws.LO_MAX, ws.MAX_WIDTH, bar_by_league.LEVEL,
         bar_by_league.MIN_BETS, window_both.NEED) = old  # fmt: skip


def _run(m: pd.DataFrame, m26: pd.DataFrame | None, groups: dict[str, str | None],
         n_search: int, shuffles: int, seed: int, wide: bool = False
         ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    level = bar_by_league.LEVEL
    rule = ("windows from 40% up, any width to 100%, 50+ bets in each period (amendment 1)"
            if wide else "windows from 50% up, 2-30 points wide")  # fmt: skip
    lines = [
        f"# Golden bars on the xG model (ADR 0033{', amendment 1' if wide else ''})", "",
        f"Calibrated chances (what Nox shows), {rule}, Bet365 prices, flat 100. "
        "Search 2019/20-2022/23, unseen 2023/24-2025/26. "
        f"{n_search} searches; Part A interval {level:.2%}. Part B luck control: {shuffles} "
        f"shuffles, a group passes when luck reaches the real count in {LUCK_MAX:.0%} or fewer.",
    ]  # fmt: skip
    chosen: dict[str, Any] = {"proven": [], "candidates": []}
    for market, mname in MARKETS.items():
        lines += ["", f"## {mname}", "", "### Part A: proof", "",
                  "| Group | Best window (search) | Search bets | Search return | Unseen bets "
                  "| Unseen return | Interval | Proven? |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for gname, lg in groups.items():
            r = bar_by_league.search(m, market, lg, seed)
            lines.append(
                f"| {gname} | {r['window']} | {r['disc_bets']:,} | {r['disc_roi']:+.1%} "
                f"| {r['hold_bets']:,} | {r['hold_roi']:+.1%} | {r['lo']:+.1%} to {r['hi']:+.1%} "
                f"| {'**PROVEN**' if r['found'] else 'no'} |"
            )
            if r["found"]:
                chosen["proven"].append({"market": market, "league": lg, "window": r["window"]})
        lines += ["", "### Part B: made money in both periods", "",
                  "| Group | Rank-1 window | Bets search / unseen | Return search / unseen "
                  "| Windows in both: real | Luck: median (95% range) | Luck >= real | Passes? "
                  "| 2026/27 so far |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for gname, lg in groups.items():
            t = window_both.both(m, market, lg)
            n_real = int((t["worse"] > 0).sum())
            lk = window_both.luck(m, market, lg, shuffles, seed)
            share = float((lk >= n_real).mean())
            ok = n_real > 0 and share <= LUCK_MAX
            top = t[t["worse"] > 0].head(1)
            luck_txt = (f"{int(np.median(lk))} ({int(np.percentile(lk, 2.5))}-"
                        f"{int(np.percentile(lk, 97.5))})")  # fmt: skip
            if top.empty:
                lines.append(f"| {gname} | none | - | - | {n_real} | {luck_txt} | {share:.0%} "
                             "| no | - |")  # fmt: skip
                continue
            w = top.iloc[0]
            c = part_c(m26, market, lg, float(w["lo"]), float(w["hi"]))
            c_txt = f"{c['bets']} bets, {c['roi']:+.1%}" if c["bets"] else "no bets"
            lines.append(
                f"| {gname} | {w['lo']:.0%}-{w['hi']:.0%} "
                f"| {int(w['bets_s'])} / {int(w['bets_u'])} "
                f"| {w['roi_s']:+.1%} / {w['roi_u']:+.1%} | {n_real} | {luck_txt} | {share:.0%} "
                f"| {'**yes**' if ok else 'no'} | {c_txt} |"
            )
            if ok:
                chosen["candidates"].append({
                    "market": market, "league": lg, "lo": float(w["lo"]), "hi": float(w["hi"]),
                    "roi_search": float(w["roi_s"]), "roi_unseen": float(w["roi_u"]),
                    "bets_search": int(w["bets_s"]), "bets_unseen": int(w["bets_u"]),
                    "luck_share": share, "c_bets": c["bets"], "c_roi": c["roi"],
                })  # fmt: skip
    lines += ["", "## Verdict", ""]
    if chosen["proven"]:
        lines += [f"* PROVEN: {p}" for p in chosen["proven"]]
    else:
        lines.append("* Part A: no window proven (as in every earlier search).")
    if chosen["candidates"]:
        for k in chosen["candidates"]:
            g = k["league"] or "all leagues"
            lines.append(f"* UNPROVEN golden bar: {MARKETS[k['market']]}, {g}, "
                         f"{k['lo']:.0%}-{k['hi']:.0%} "
                         f"(luck reached it in {k['luck_share']:.0%})")  # fmt: skip
    else:
        lines.append("* Part B: no group beat luck. No golden bar for these two bet types.")
    return "\n".join(lines) + "\n", chosen
