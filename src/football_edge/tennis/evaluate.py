"""ADR 0030 test: surface Elo vs a ranking baseline and the closing market, 2025-2026."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from football_edge.models.calibration import block_bootstrap
from football_edge.tennis.elo import run

TEST = (2025, 2026)
FIT = (2015, 2024)


def _rank_x(df: pd.DataFrame) -> np.ndarray:
    """log(loser rank) - log(winner rank): positive when the winner was better ranked."""
    rw = df["WRank"].fillna(1500).clip(lower=1)
    rl = df["LRank"].fillna(1500).clip(lower=1)
    out: np.ndarray = (np.log(rl) - np.log(rw)).to_numpy(float)
    return out


def rank_model(df: pd.DataFrame) -> LogisticRegression:
    x = _rank_x(df)
    xx = np.r_[x, -x].reshape(-1, 1)  # each match both ways round: symmetric, no intercept
    yy = np.r_[np.ones(len(x)), np.zeros(len(x))]
    return LogisticRegression(fit_intercept=False, C=1e6).fit(xx, yy)


def slope(p_winner: np.ndarray) -> float:
    """Calibration slope on the favourite's side (1.0 = honest)."""
    fav = p_winner >= 0.5
    p_fav = np.where(fav, p_winner, 1 - p_winner)
    y = fav.astype(int)
    logit = np.log(p_fav / (1 - p_fav)).reshape(-1, 1)
    m = LogisticRegression(C=1e6).fit(logit, y)
    return float(m.coef_[0][0])


def loss(p_winner: np.ndarray) -> np.ndarray:
    out: np.ndarray = -np.log(np.clip(p_winner, 1e-6, 1))
    return out


def report(df: pd.DataFrame) -> tuple[str, dict[str, float | bool]]:
    elo = run(df)
    d = df.join(elo, how="inner")
    fit = d[d["season"].between(*FIT)]
    rm = rank_model(fit)
    d["p_rank"] = rm.predict_proba(_rank_x(d).reshape(-1, 1))[:, 1]
    inv_w, inv_l = 1 / d["AvgW"], 1 / d["AvgL"]
    d["p_mkt"] = inv_w / (inv_w + inv_l)
    t = d[d["season"].between(*TEST)].copy()
    week = t["Date"] - pd.to_timedelta(t["Date"].dt.dayofweek, unit="D")
    blocks = (t["tour"] + "|" + week.dt.strftime("%Y-%m-%d")).to_numpy()
    le, lr = loss(t["p_elo"].to_numpy()), loss(t["p_rank"].to_numpy())
    diff = le - lr
    lo, hi = block_bootstrap(diff, blocks)
    sl = slope(t["p_elo"].to_numpy())
    res = {
        "n": len(t),
        "elo": le.mean(),
        "rank": lr.mean(),
        "diff": diff.mean(),
        "lo": lo,
        "hi": hi,
        "slope": sl,
        "pass_beat": hi < 0,
        "pass_slope": 0.90 <= sl <= 1.10,
    }
    lines = [
        "# Tennis surface Elo (ADR 0030)",
        "",
        f"Scored: {TEST[0]}-{TEST[1]}, completed tour-level matches, ATP + WTA: {len(t):,}. "
        "Log loss per match (lower is better).",
        "",
        "| Model | All | ATP | WTA | Accuracy |",
        "|---|---|---|---|---|",
    ]
    m = t.dropna(subset=["p_mkt"])
    for name, col, frame in (
        ("Surface Elo (the model)", "p_elo", t),
        ("Overall-only Elo", "p_elo_all", t),
        ("Ranking baseline", "p_rank", t),
        (f"Closing market ({len(m):,} with odds)", "p_mkt", m),
    ):
        by = {tour: loss(g[col].to_numpy()).mean() for tour, g in frame.groupby("tour")}
        acc = (frame[col] > 0.5).mean()
        lines.append(
            f"| {name} | {loss(frame[col].to_numpy()).mean():.4f} | {by.get('ATP', np.nan):.4f} | "
            f"{by.get('WTA', np.nan):.4f} | {acc:.1%} |"
        )
    mm = loss(m["p_elo"].to_numpy()).mean() - loss(m["p_mkt"].to_numpy()).mean()
    lines += [
        "",
        "Rule 1, Elo beats ranking: difference "
        f"{res['diff']:+.4f} (95% {lo:+.4f} to {hi:+.4f}): "
        f"**{'PASS' if res['pass_beat'] else 'FAIL'}**.",
        f"Rule 2, honest: calibration slope {sl:.3f} (needs 0.90-1.10): "
        f"**{'PASS' if res['pass_slope'] else 'FAIL'}**.",
        "",
        f"Secondary: Elo minus market on the same matches {mm:+.4f} per match.",
        "",
    ]
    lines += ["By surface (Elo / market log loss):", ""]
    for s, g in m.groupby("Surface"):
        lines.append(
            f"- {s}: {loss(g['p_elo'].to_numpy()).mean():.4f} / "
            f"{loss(g['p_mkt'].to_numpy()).mean():.4f} ({len(g):,} matches)"
        )
    verdict = res["pass_beat"] and res["pass_slope"]
    lines += [
        "",
        "**PASS: build the daily tennis run (paper only).**"
        if verdict
        else "**FAIL: stop and report.**",
    ]
    return "\n".join(lines) + "\n", res
