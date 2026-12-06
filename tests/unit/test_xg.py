"""ADR 0032: Understat xG download parsing, name matching, and the xG learning target."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_edge.data import understat
from football_edge.evaluation.runner import _RESULT_COLS
from football_edge.models.dixon_coles import DixonColes, DixonColesParams


def _date(i, h, a, hg, ag, xh, xa, day, played=True):
    return {"id": str(i), "isResult": played, "h": {"id": "1", "title": h},
            "a": {"id": "2", "title": a}, "goals": {"h": str(hg), "a": str(ag)},
            "xG": {"h": str(xh), "a": str(xa)} if played else {"h": None, "a": None},
            "datetime": f"{day} 19:00:00"}  # fmt: skip


DATES = [
    _date(1, "Manchester United", "Fulham", 1, 0, 2.42, 0.63, "2024-08-16"),
    _date(2, "Ipswich", "Liverpool", 0, 2, 0.48, 2.0, "2024-08-17"),
    _date(3, "Liverpool", "Manchester United", 3, 0, 2.1, 0.5, "2024-09-01"),
    _date(4, "Fulham", "Ipswich", 0, 0, 0.0, 0.0, "2025-05-25", played=False),
]


def test_parse_json_dict_list_and_html():
    assert len(understat.dates_from_json(json.dumps({"dates": DATES, "teams": {}}))) == 4
    assert len(understat.dates_from_json(json.dumps(DATES))) == 4
    # the league page escapes the JSON as \x22 etc. inside JSON.parse('...')
    esc = "".join(f"\\x{ord(c):02x}" if c in "\"'{}" else c for c in json.dumps(DATES))
    html = f"<script>var datesData = JSON.parse('{esc}');</script>"
    assert understat.dates_from_html(html)[2]["h"]["title"] == "Liverpool"
    with pytest.raises(understat.UnderstatError):
        understat.dates_from_json(json.dumps({"teams": {}}))
    with pytest.raises(understat.UnderstatError):
        understat.dates_from_html("<html></html>")


def test_to_frame_keeps_played_matches_only():
    f = understat.to_frame(DATES, "E0", 2024)
    assert len(f) == 3 and f["HXG"].tolist() == [2.42, 0.48, 2.1]
    assert f["date"].iloc[0] == pd.Timestamp("2024-08-16")


def _ours():
    return pd.DataFrame({
        "league": "E0", "season": 2024,
        "date": pd.to_datetime(["2024-08-16", "2024-08-17", "2024-09-01", "2024-09-02"]),
        "home": ["Man United", "Ipswich", "Liverpool", "Fulham"],
        "away": ["Fulham", "Liverpool", "Man United", "Ipswich"],
        "FTHG": [1, 0, 3, 2], "FTAG": [0, 2, 0, 2],
    })  # fmt: skip


def test_names_matched_by_fixture_and_attached_in_order():
    us = understat.to_frame(DATES, "E0", 2024)
    names = understat.name_map(us, _ours())
    assert names[("E0", "Manchester United")] == "Man United"
    assert names[("E0", "Liverpool")] == "Liverpool"
    table, cover = understat.xg_table(us, _ours())
    assert cover["with_xg"] == 3 and cover["matches"] == 4 and cover["unmatched_names"] == []
    ours = _ours().iloc[::-1]  # any order: rows come back in the same order
    out = understat.attach(ours, table)
    assert list(out.index) == list(ours.index)
    assert np.isnan(out["HXG"].iloc[0]) and out["HXG"].iloc[1] == 2.1


def test_xg_is_hidden_from_the_predicted_match():
    assert {"HXG", "AXG"} <= set(_RESULT_COLS)


def _train():
    df = _ours().assign(HST=[5, 2, 7, 3], AST=[1, 6, 2, 4], HXG=[2.4, 0.5, 2.1, np.nan],
                        AXG=[0.6, 2.0, 0.5, np.nan])  # fmt: skip
    return df


def test_xg_weight_zero_is_the_locked_model():
    df = _train()
    x, y = df["FTHG"].to_numpy(np.intp), df["FTAG"].to_numpy(np.intp)
    a = DixonColes(DixonColesParams(shots_weight=0.25))._targets(df, x, y)
    b = DixonColes(DixonColesParams(shots_weight=0.25, xg_weight=0.0))._targets(
        df.drop(columns=["HXG", "AXG"]), x, y
    )
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1])


def test_xg_blend_and_fallback():
    df = _train()
    x, y = df["FTHG"].to_numpy(np.intp), df["FTAG"].to_numpy(np.intp)
    tx, ty = DixonColes(DixonColesParams(shots_weight=0.0, xg_weight=1.0))._targets(df, x, y)
    rate = (1 + 0 + 0 + 2 + 3 + 0) / (2.4 + 0.6 + 0.5 + 2.0 + 2.1 + 0.5)  # goals per xG
    np.testing.assert_allclose(tx[:3], np.array([2.4, 0.5, 2.1]) * rate)
    assert tx[3] == 2 and ty[3] == 2  # no xG: falls back to goals
    with pytest.raises(ValueError):
        DixonColes(DixonColesParams(shots_weight=0.5, xg_weight=0.75))._targets(df, x, y)


def test_fit_with_xg_runs():
    rng = np.random.default_rng(1)
    rows = []
    teams = "ABCDEF"
    for w in range(20):
        for i, h in enumerate(teams):
            a = teams[(i + 1 + w % 5) % 6]
            if h == a:
                continue
            hg, ag = rng.poisson(1.5), rng.poisson(1.1)
            rows.append(("E0", 2024, pd.Timestamp("2024-08-01") + pd.Timedelta(days=7 * w), h, a,
                         hg, ag, hg + rng.normal(0, 0.3), ag + rng.normal(0, 0.3)))  # fmt: skip
    df = pd.DataFrame(rows, columns=["league", "season", "date", "home", "away", "FTHG", "FTAG",
                                     "HXG", "AXG"])  # fmt: skip
    df["FTR"] = np.select([df.FTHG > df.FTAG, df.FTHG < df.FTAG], ["H", "A"], "D")
    m = DixonColes(DixonColesParams(xg_weight=0.5))
    m.fit(df)
    fx = df[["league", "season", "date", "home", "away"]].head(3)
    p = m.predict_proba(fx)
    assert np.allclose(np.asarray(p).sum(axis=1), 1.0)


def test_verdict_and_coverage_gate(tmp_path):
    from football_edge.evaluation import xg_test

    q = {"n": 100, "n_2026": 10, "champ": 2.35, "chall": 2.34, "diff": -0.01, "lo": -0.02,
         "hi": -0.001, "diff_2026": -0.01, "pass": True}  # fmt: skip
    cover = {"with_xg": 99, "matches": 100, "coverage": 0.99, "by_league": {"E0": 0.99},
             "unmatched_names": []}  # fmt: skip
    text = xg_test.verdict({"X": q, "Y": {**q, "pass": False}}, {"X": 0.5, "Y": 0.25}, cover)
    assert "PASS: X: xG instead of shots (xg_weight 0.50)" in text
    with pytest.raises(SystemExit, match="below the 97% gate"):
        xg_test.run(pd.DataFrame(), {**cover, "coverage": 0.9}, {}, tmp_path, 1500)


def test_maintenance_page_is_reported(monkeypatch):
    page = "<html><title>Understat.com</title><p>We will come back soon</p></html>"
    monkeypatch.setattr(understat, "_get", lambda url, headers, timeout=30.0: page)
    with pytest.raises(understat.UnderstatDownError, match="maintenance"):
        understat.fetch_season("EPL", 2024)


def test_archive_shots_become_match_xg():
    shots = pd.DataFrame({
        "match_id": [7, 7, 7, 8], "season": 2024, "home_team": ["A", "A", "A", "C"],
        "away_team": ["B", "B", "B", "D"], "home_goals": [1, 1, 1, 0],
        "away_goals": [0, 0, 0, 0], "date": "2024-08-16 19:00:00",
        "h_a": ["h", "a", np.nan, "a"], "home_away": [np.nan, np.nan, "h", np.nan],
        "xG": [0.4, 0.2, 0.3, 0.1],
    })  # fmt: skip
    m = understat.archive_matches(shots, "E0").set_index("us_home")
    assert m.loc["A", "HXG"] == pytest.approx(0.7) and m.loc["A", "AXG"] == pytest.approx(0.2)
    assert m.loc["C", "HXG"] == 0.0 and m.loc["C", "AXG"] == pytest.approx(0.1)  # no shots = 0


def test_live_downloads_win_over_the_archive(tmp_path, monkeypatch):
    (tmp_path / "understat").mkdir()
    (tmp_path / "understat" / "E0_2024.json").write_text(json.dumps(DATES), encoding="utf-8")
    arch_dir = tmp_path / "understat_archive"
    arch_dir.mkdir()
    (arch_dir / "EPL_shot_data.rds").write_bytes(b"")
    arch = pd.concat([understat.to_frame(DATES, "E0", 2024).assign(HXG=9.0),
                      understat.to_frame(DATES, "E0", 2023)])  # fmt: skip
    monkeypatch.setattr(understat, "read_archive", lambda d: arch)
    out = understat.read_sources(tmp_path)
    assert sorted(out["season"].unique()) == [2023, 2024]
    assert 9.0 not in out[out["season"] == 2024]["HXG"].tolist()


def test_compare_window_scores_2020_to_2024_only():
    from football_edge.evaluation import xg_test

    rows = pd.DataFrame({"row": range(6), "season": [2019, 2020, 2021, 2024, 2025, 2026]})
    champ = rows.assign(loss=2.0)
    chall = rows.assign(loss=[0.0, 1.9, 1.9, 1.9, 0.0, 0.0])
    matches = pd.DataFrame({"league": "E0", "date": pd.date_range("2020-01-06", periods=6,
                                                                   freq="7D")})  # fmt: skip
    q = xg_test.compare_window(champ, chall, matches)
    assert q["n"] == 3 and q["diff"] == pytest.approx(-0.1)


def _next(props):
    data = json.dumps({"props": {"pageProps": props}})
    return f'<html><script id="__NEXT_DATA__" type="application/json">{data}</script></html>'


def test_fotmob_match_page_and_fixtures():
    from football_edge.data import fotmob

    xg_row = {"title": "Expected goals (xG)", "key": "expected_goals", "stats": ["2.27", "0.94"],
              "rawStats": [{"value": 2.27}, {"value": 0.94}]}  # fmt: skip
    title = {"key": "expected_goals", "stats": [None, None], "rawStats": [None, None]}
    page = _next({
        "general": {"matchId": "4193490", "matchTimeUTCDate": "2023-09-03T15:30:00.000Z",
                    "homeTeam": {"name": "Arsenal"}, "awayTeam": {"name": "Manchester United"},
                    "finished": True, "coverageLevel": "xG"},
        "header": {"teams": [{"score": 3}, {"score": 1}]},
        "content": {"stats": {"Periods": {
            "All": {"stats": [{"stats": [title, xg_row]}]},
            "FirstHalf": {"stats": [{"stats": [{**xg_row, "rawStats": [{"value": 0.8},
                                                                        {"value": 0.3}]}]}]}}}},
    })  # fmt: skip
    rec = fotmob.match_record(fotmob.page_props(page))
    assert (rec["hg"], rec["ag"], rec["xg_home"], rec["xg_away"]) == (3, 1, 2.27, 0.94)
    no_xg = fotmob.match_record(fotmob.page_props(_next({"general": {"finished": True}})))
    assert no_xg["xg_home"] is None
    fx = fotmob.fixtures({"fixtures": {"allMatches": [
        {"id": 1, "home": {"name": "A"}, "away": {"name": "B"},
         "status": {"utcTime": "2023-08-11T19:00:00Z", "finished": True}},
        {"id": 2, "home": {"name": "C"}, "away": {"name": "D"},
         "status": {"utcTime": "2023-08-12T19:00:00Z", "finished": False}}]}})  # fmt: skip
    assert [f["finished"] for f in fx] == [True, False] and fx[0]["id"] == "1"
    with pytest.raises(fotmob.FotMobError):
        fotmob.page_props("<html></html>")


def test_fotmob_download_resumes_and_reads_back(tmp_path, monkeypatch):
    from football_edge.data import fotmob

    monkeypatch.setattr(fotmob, "fixture_list", lambda lg, s: [
        {"id": "1", "finished": True}, {"id": "2", "finished": True},
        {"id": "3", "finished": False}])  # fmt: skip
    calls = []

    def page(url):
        calls.append(url)
        return _next({"general": {"matchId": url.rsplit("/", 1)[1], "finished": True,
                                  "matchTimeUTCDate": "2023-08-11T19:00:00Z",
                                  "homeTeam": {"name": "A"}, "awayTeam": {"name": "B"}},
                      "header": {"teams": [{"score": 1}, {"score": 0}]},
                      "content": {"stats": {"Periods": {"All": {
                          "key": "expected_goals", "stats": ["1.1", "0.4"],
                          "rawStats": [{"value": 1.1}, {"value": 0.4}]}}}}})  # fmt: skip

    monkeypatch.setattr(fotmob, "_get", page)
    lines = list(fotmob.download(tmp_path, [2023], ["E0"], pause=0, log=lambda *_: None))
    assert "2 new" in lines[0] and len(calls) == 2
    list(fotmob.download(tmp_path, [2023], ["E0"], pause=0, log=lambda *_: None))
    assert len(calls) == 2  # nothing fetched twice
    df = fotmob.read_all(tmp_path)
    assert len(df) == 2 and df["HXG"].tolist() == [1.1, 1.1] and set(df["league"]) == {"E0"}


def test_blend_uses_understat_then_scaled_fotmob() -> None:
    from football_edge.data.xg import blend

    k = {"league": "E0", "home": "A", "away": "B"}
    us = pd.DataFrame([{**k, "season": 2024, "HXG": 1.0, "AXG": 2.0},
                       {**k, "season": 2025, "HXG": 9.0, "AXG": 9.0}])  # fmt: skip
    fm = pd.DataFrame([{**k, "season": 2024, "HXG": 5.0, "AXG": 5.0},
                       {**k, "season": 2025, "HXG": 1.0, "AXG": 2.0}])  # fmt: skip
    out = blend(us, fm, {"E0": 1.1}, 2025).set_index("season")
    assert out.loc[2024, "HXG"] == 1.0
    assert out.loc[2025, "HXG"] == pytest.approx(1.1)
    assert out.loc[2025, "AXG"] == pytest.approx(2.2)
    with pytest.raises(ValueError, match="no FotMob scale"):
        blend(us, fm, {}, 2025)


def test_read_archive_falls_back_to_csv(tmp_path: Path) -> None:
    from football_edge.data.understat import read_archive

    assert read_archive(tmp_path).empty
    pd.DataFrame([{"league": "E0", "season": 2020, "date": "2020-09-12", "us_home": "A",
                   "us_away": "B", "hg": 1, "ag": 0, "HXG": 1.2, "AXG": 0.4}]).to_csv(
        tmp_path / "matches.csv", index=False)  # fmt: skip
    got = read_archive(tmp_path)
    assert len(got) == 1 and got["date"].dtype.kind == "M"


def test_fotmob_recent() -> None:
    from football_edge.data.fotmob import _recent

    now = pd.Timestamp.now(tz="UTC")
    assert _recent((now - pd.Timedelta(hours=5)).isoformat(), days=3)
    assert not _recent((now - pd.Timedelta(days=10)).isoformat(), days=3)
    assert _recent(None, days=3)
