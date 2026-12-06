"""Live expected goals (ADR 0032): one xG table for every played match, attached to the matches.

Sources, fixed by ADR 0032 (second amendment):
* up to `understat_until` (2024/25): Understat, from the worldfootballR archive
  (data/raw/understat_archive: the .rds shot files, or matches.csv derived from them);
* from `fotmob_from` (2025/26): FotMob (Opta) xG x a per-league scale `scale`, fitted on
  2023/24-2024/25 where both sources exist.

`build` writes data/processed/xg.parquet (league, season, home, away, HXG, AXG) and is run by
`football-edge build-xg` and by the daily run after the new FotMob matches are downloaded.
`load_matches` attaches it whenever the goals model uses xG (xg_weight > 0).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from football_edge.config import Config
from football_edge.data import fotmob, understat

log = logging.getLogger(__name__)
KEYS = ["league", "season", "home", "away"]


def enabled(cfg: Config) -> bool:
    return float(cfg.models.get("dixon_coles", {}).get("xg_weight", 0.0) or 0.0) > 0.0


def table_path(cfg: Config) -> Any:
    return cfg.processed_dir / "xg.parquet"


def blend(
    us_table: pd.DataFrame, fm_table: pd.DataFrame, scale: dict[str, float], fotmob_from: int
) -> pd.DataFrame:
    """Understat xG before `fotmob_from`, FotMob x scale from it on."""
    fm = fm_table[fm_table["season"] >= fotmob_from].copy()
    s = fm["league"].map({k: float(v) for k, v in scale.items()})
    if s.isna().any():
        missing = sorted(set(fm.loc[s.isna(), "league"]))
        raise ValueError(f"no FotMob scale for {missing} in config `xg.scale`")
    fm["HXG"], fm["AXG"] = fm["HXG"] * s, fm["AXG"] * s
    us = us_table[us_table["season"] < fotmob_from]
    out = pd.concat([us[[*KEYS, "HXG", "AXG"]], fm[[*KEYS, "HXG", "AXG"]]], ignore_index=True)
    return out.drop_duplicates(KEYS).reset_index(drop=True)


def build(cfg: Config, matches: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The live xG table and a coverage report per season; saved to data/processed/xg.parquet."""
    x = cfg.xg
    fotmob_from = int(x.get("fotmob_from", 2025))
    us_table, _ = understat.xg_table(understat.read_sources(cfg.raw_dir), matches)
    fm_table, _ = understat.xg_table(fotmob.read_all(cfg.raw_dir / "fotmob"), matches)
    table = blend(us_table, fm_table, dict(x.get("scale") or {}), fotmob_from)
    played = matches.dropna(subset=["FTHG"])
    hit = played.merge(table, on=KEYS, how="left")["HXG"].notna()
    by = hit.groupby(played["season"].to_numpy()).mean().round(4)
    cover = {int(str(k)): float(v) for k, v in by.items()}
    report = {"rows": len(table), "coverage_by_season": cover,
              "last_season": float(by.iloc[-1]) if len(by) else 0.0}  # fmt: skip
    table_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(table_path(cfg), index=False)
    return table, report


def attach_live(cfg: Config, matches: pd.DataFrame) -> pd.DataFrame:
    """`matches` with HXG / AXG from the saved table (unchanged if xG is off or not built)."""
    if not enabled(cfg):
        return matches
    path = table_path(cfg)
    if not path.exists():
        log.warning("xG is on but %s is missing: run `football-edge build-xg`", path)
        return matches
    return understat.attach(matches, pd.read_parquet(path))
