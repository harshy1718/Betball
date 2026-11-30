"""Surface Elo (ADR 0030): overall and per-surface ratings, K = 250 / (n + 5) ** 0.4, the
prediction averages the two. Each match is predicted from ratings before it."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd


def k(n: int) -> float:
    return float(250.0 / (n + 5) ** 0.4)


def expected(ra: float, rb: float) -> float:
    return float(1.0 / (1.0 + 10 ** ((rb - ra) / 400.0)))


def run(df: pd.DataFrame, blend: float = 0.5) -> pd.DataFrame:
    """Per completed match: pre-match P(winner wins) for the blended and the overall-only Elo,
    and the favourite's side. Ratings are kept per tour."""
    rating: dict[tuple[str, str, str], float] = defaultdict(lambda: 1500.0)
    played: dict[tuple[str, str, str], int] = defaultdict(int)
    rows = []
    done = df[df["completed"]]
    cols = zip(
        done.index, done["tour"], done["Surface"], done["Winner"], done["Loser"], strict=True
    )
    for idx, t_, s_, w_, l_ in cols:
        t, s, w, lo = str(t_), str(s_), str(w_), str(l_)
        ow, ol, sw, sl = (t, "all", w), (t, "all", lo), (t, s, w), (t, s, lo)
        p_all = expected(rating[ow], rating[ol])
        bw = (1 - blend) * rating[ow] + blend * rating[sw]
        bl = (1 - blend) * rating[ol] + blend * rating[sl]
        p_blend = expected(bw, bl)
        rows.append((idx, p_blend, p_all, min(played[ow], played[ol])))
        for a, b in ((ow, ol), (sw, sl)):
            e = expected(rating[a], rating[b])
            rating[a] += k(played[a]) * (1 - e)
            rating[b] -= k(played[b]) * (1 - e)
            played[a] += 1
            played[b] += 1
    out = pd.DataFrame(rows, columns=["idx", "p_elo", "p_elo_all", "min_played"]).set_index("idx")
    return out
