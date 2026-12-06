"""ADR 0032: does learning team ratings from expected goals (xG) beat the live model?

Stages, each cached under reports/challenger/xg/ so a rerun picks up where it stopped:
1. coverage gate: at least 97% of our played matches since 2014/15 must have xG;
2. tuning: `xg_weight` per challenger on 2018/19-2019/20, match-result log loss (as every
   earlier setting);
3. each tuned challenger refitted on every weekly fold 2018/19-2026/27;
4. its own five-number calibration (ADR 0020) fitted season by season on earlier seasons, and
   the per-match loss compared with the live chain at 97.5% (Bonferroni for 2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from football_edge.evaluation.folds import make_folds
from football_edge.evaluation.promoted_spread import promoted_early, run_part, walk_forward
from football_edge.evaluation.tuning import grid_search
from football_edge.models.registry import model_factory

COVERAGE_GATE = 0.97
FIRST, LAST = 2020, 2024  # scored seasons (ADR 0032 amendment: xG exists to 2024/25)
LEVEL = 1 - 0.05 / 2
CHALLENGERS: dict[str, dict[str, Any]] = {
    "X": {"name": "X: xG instead of shots", "shots_weight": 0.0,
          "grid": [0.25, 0.5, 0.75]},
    "Y": {"name": "Y: xG on top of shots", "shots_weight": 0.25, "grid": [0.25, 0.5]},
}  # fmt: skip


def tune(matches: pd.DataFrame, base: dict[str, Any], key: str, out: Path, min_train: int) -> float:
    """Best `xg_weight` for one challenger on 2018/19-2019/20 (cached as tune_<key>.csv)."""
    path = out / f"tune_{key}.csv"
    if not path.exists():
        c = CHALLENGERS[key]
        folds = make_folds(matches, 2018, 2019, min_train)
        params = {**base, "shots_weight": c["shots_weight"]}
        table = grid_search(matches, folds, "dixon_coles_xg", params,
                            {"xg_weight": c["grid"]}, (2018, 2019))  # fmt: skip
        table.to_csv(path, index=False, float_format="%.5f")
    return float(pd.read_csv(path).iloc[0]["xg_weight"])


def refit(
    matches: pd.DataFrame, base: dict[str, Any], key: str, w: float, out: Path, min_train: int
) -> pd.DataFrame:
    """Weekly walk-forward 2018/19-2026/27 for one tuned challenger (cached)."""
    path = out / f"walk_forward_{key}.parquet"
    if not path.exists():
        from football_edge.evaluation.runner import walk_forward as wf

        params = {**base, "shots_weight": CHALLENGERS[key]["shots_weight"], "xg_weight": w}
        folds = make_folds(matches, 2018, LAST, min_train)
        wf(matches, folds, model_factory("dixon_coles_xg", params)).to_parquet(path)
    return pd.read_parquet(path)


def calibrated_rows(
    matches: pd.DataFrame, preds: pd.DataFrame, key: str, out: Path
) -> pd.DataFrame:
    """The challenger's per-match loss after its own five-number calibration (cached)."""
    path = out / f"{key}.parquet"
    if not path.exists():
        flag = promoted_early(matches.reset_index(drop=True))
        rows, maps = walk_forward(preds, flag, None)
        rows.to_parquet(path)
        maps.to_csv(out / f"{key}_maps.csv", index=False)
    return pd.read_parquet(path)


def compare_window(
    champ: pd.DataFrame, chall: pd.DataFrame, matches: pd.DataFrame, level: float = LEVEL
) -> dict[str, Any]:
    """Paired per-match difference (challenger - champion) on FIRST..LAST, league x week blocks."""
    from football_edge.models.calibration import block_bootstrap

    j = champ.merge(chall, on="row", suffixes=("_c", "_x"))
    j = j[j["season_c"].between(FIRST, LAST)]
    m = matches.reset_index(drop=True).loc[j["row"]]
    week = m["date"] - pd.to_timedelta(m["date"].dt.dayofweek, unit="D")
    blocks = (m["league"].astype(str) + "|" + week.dt.strftime("%Y-%m-%d")).to_numpy()
    d = (j["loss_x"] - j["loss_c"]).to_numpy()
    lo, hi = block_bootstrap(d, blocks, level=level)
    per = (j.assign(d=d).groupby("season_c")["d"].mean()).round(5).to_dict()
    return {"n": len(j), "champ": float(j["loss_c"].mean()), "chall": float(j["loss_x"].mean()),
            "diff": float(d.mean()), "lo": lo, "hi": hi, "per_season": per,
            "pass": bool(hi < 0)}  # fmt: skip


def champion_rows(matches: pd.DataFrame, reports: Path, out: Path) -> pd.DataFrame:
    ev = reports / "evaluation" / "dixon_coles"
    champ = pd.concat(
        [pd.read_parquet(ev / "predictions.parquet"),
         pd.read_parquet(ev / "predictions_2026.parquet")],
        ignore_index=True,
    )  # fmt: skip
    return run_part("champion", matches, champ, None, out)


def verdict(
    res: dict[str, dict[str, Any]], weights: dict[str, float], cover: dict[str, Any]
) -> str:
    lines = [
        "# Expected goals from Understat (ADR 0032, amended)", "",
        f"xG coverage: {cover['with_xg']:,} of {cover['matches']:,} played matches 2015/16-"
        f"2024/25 ({cover['coverage']:.1%}); by league {cover['by_league']}.", "",
        f"Per match: match result + over/under 2.5 + both-score log loss, lower is better, each "
        f"model with its own five-number calibration, seasons {FIRST}/{FIRST % 100 + 1:02d}-"
        f"{LAST}/{LAST % 100 + 1:02d}. Interval: 97.5% (Bonferroni for 2), blocks = league x week.",
        "",
        "| Challenger | xg_weight (tuned) | Matches | Live model | Challenger | Difference | "
        "97.5% interval | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for k, q in res.items():
        lines.append(
            f"| {CHALLENGERS[k]['name']} | {weights[k]:.2f} | {q['n']:,} | {q['champ']:.5f} | "
            f"{q['chall']:.5f} | {q['diff']:+.5f} | {q['lo']:+.5f} to {q['hi']:+.5f} | "
            f"{'PASS' if q['pass'] else 'FAIL'} |"
        )
    lines += ["", "Difference by season (challenger - live model):", ""]
    for k, q in res.items():
        per = ", ".join(f"{int(y)}: {v:+.5f}" for y, v in q.get("per_season", {}).items())
        lines.append(f"- {CHALLENGERS[k]['name']}: {per}")
    passed = [k for k, q in res.items() if q["pass"]]
    if passed:
        best = min(passed, key=lambda k: res[k]["diff"])
        name = f"{CHALLENGERS[best]['name']} (xg_weight {weights[best]:.2f})"
        lines += ["", f"**PASS: {name}. It can go live only with a daily xG source and after the "
                      "live record's first checkpoint (ADR 0032).**"]  # fmt: skip
    else:
        lines += ["", "**FAIL: the live model stays.**"]
    return "\n".join(lines) + "\n"


def run(
    matches: pd.DataFrame,
    cover: dict[str, Any],
    base: dict[str, Any],
    reports: Path,
    min_train: int,
) -> str:
    """The whole test. `matches` must already carry HXG / AXG (understat.attach)."""
    if cover["coverage"] < COVERAGE_GATE:
        raise SystemExit(
            f"xG coverage {cover['coverage']:.1%} is below the {COVERAGE_GATE:.0%} gate "
            f"(ADR 0032). Unmatched Understat names: {cover['unmatched_names'][:30]}"
        )
    out = reports / "challenger" / "xg"
    out.mkdir(parents=True, exist_ok=True)
    champ = champion_rows(matches, reports, out)
    weights, res = {}, {}
    for key in CHALLENGERS:
        weights[key] = tune(matches, base, key, out, min_train)
        preds = refit(matches, base, key, weights[key], out, min_train)
        rows = calibrated_rows(matches, preds, key, out)
        res[key] = compare_window(champ, rows, matches)
    text = verdict(res, weights, cover)
    (out / "verdict.md").write_text(text, encoding="utf-8")
    return text


# -- second amendment: FotMob for the seasons after the Understat archive ----------------------
AGREE_MIN = 0.90
OVERLAP = (2023, 2024)


def fotmob_agreement(
    us_table: pd.DataFrame, fm_table: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, float]]:
    """Pooled team-match correlation of FotMob vs Understat xG on OVERLAP, and per-league scale
    s = Understat total / FotMob total there."""
    keys = ["league", "season", "home", "away"]
    us = us_table[us_table["season"].isin(OVERLAP)]
    fm = fm_table[fm_table["season"].isin(OVERLAP)]
    j = us.merge(fm, on=keys, suffixes=("_us", "_fm"))
    a = pd.concat([j["HXG_us"], j["AXG_us"]]).to_numpy()
    b = pd.concat([j["HXG_fm"], j["AXG_fm"]]).to_numpy()
    corr = float(pd.Series(a).corr(pd.Series(b)))
    scale = {}
    for lg, g in j.groupby("league"):
        scale[str(lg)] = float((g["HXG_us"].sum() + g["AXG_us"].sum())
                               / (g["HXG_fm"].sum() + g["AXG_fm"].sum()))  # fmt: skip
    by = {str(lg): round(float(pd.concat([g["HXG_us"], g["AXG_us"]]).corr(
        pd.concat([g["HXG_fm"], g["AXG_fm"]]))), 3) for lg, g in j.groupby("league")}  # fmt: skip
    return {"matches": len(j), "corr": corr, "by_league": by, "pass": corr >= AGREE_MIN}, scale


def blend_tables(
    us_table: pd.DataFrame, fm_table: pd.DataFrame, scale: dict[str, float], fm_seasons: set[int]
) -> pd.DataFrame:
    """Understat xG, with FotMob x s in place of it for `fm_seasons`."""
    fm = fm_table[fm_table["season"].isin(fm_seasons)].copy()
    s = fm["league"].map(scale).astype(float)
    fm["HXG"], fm["AXG"] = fm["HXG"] * s, fm["AXG"] * s
    us = us_table[~us_table["season"].isin(fm_seasons)]
    keys = ["league", "season", "home", "away"]
    return pd.concat([us, fm[[*keys, "HXG", "AXG"]]], ignore_index=True).drop_duplicates(keys)
