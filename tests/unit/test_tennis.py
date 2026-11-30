"""ADR 0030 tennis Elo."""

import pandas as pd
import pytest

from football_edge.tennis.elo import expected, k, run


def test_expected_is_symmetric_and_k_shrinks() -> None:
    assert expected(1600, 1500) + expected(1500, 1600) == pytest.approx(1.0)
    assert expected(1500, 1500) == pytest.approx(0.5)
    assert k(0) > k(10) > k(100)


def test_run_predicts_before_updating_and_skips_unfinished() -> None:
    df = pd.DataFrame(
        {
            "tour": "ATP",
            "Surface": ["Hard", "Hard", "Clay"],
            "Winner": ["A", "A", "B"],
            "Loser": ["B", "B", "A"],
            "completed": [True, True, False],
        }
    )
    out = run(df)
    assert list(out.index) == [0, 1]
    assert out.loc[0, "p_elo"] == pytest.approx(0.5)
    assert out.loc[1, "p_elo"] > 0.5
