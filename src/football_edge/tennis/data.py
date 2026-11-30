"""Load tennis-data.co.uk season files (ATP `2026_2026.xlsx`, WTA `2026w_2026.xlsx`)."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

FILE = re.compile(r"^(\d{4})(w?)_\d{4}\.xlsx?$")
KEEP = ["Date", "Tournament", "Surface", "Round", "Best of", "Winner", "Loser", "WRank",
        "LRank", "Comment", "AvgW", "AvgL", "PSW", "PSL"]  # fmt: skip


def load(folder: Path, first: int = 2013) -> pd.DataFrame:
    """All matches, oldest first, with tour (ATP / WTA), season and a running order."""
    parts = []
    for f in sorted(folder.iterdir()):
        m = FILE.match(f.name)
        if not m or int(m.group(1)) < first:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.read_excel(f)
        d = d.reindex(columns=KEEP)
        d["tour"] = "WTA" if m.group(2) else "ATP"
        d["season"] = int(m.group(1))
        d["file_order"] = np.arange(len(d))
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ("WRank", "LRank", "AvgW", "AvgL", "PSW", "PSL"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Surface"] = df["Surface"].replace({"Carpet": "Hard"})
    df["completed"] = df["Comment"].astype(str).str.strip().eq("Completed")
    df = df.dropna(subset=["Date", "Winner", "Loser"])
    df["Winner"], df["Loser"] = df["Winner"].str.strip(), df["Loser"].str.strip()
    return df.sort_values(["Date", "tour", "season", "file_order"], kind="stable").reset_index(
        drop=True
    )
