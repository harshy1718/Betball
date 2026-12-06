# 0033 Golden bars on the xG model: pre-registered rules

Status: pre-registered 2026-12-06, before any search on the xG model's predictions was run.
Result appended below after.

## Why

The xG model went live on 6 Dec 2026 (ADR 0032). The match-winner and over/under golden bars
were found on the old model's chances *before adjustment*. The new model's raw chances are bent
differently, so those windows mean nothing now and were paused. Harsh: find the new golden bars.

## What changes from the old searches (ADR 0014, 0015 and `window-search --both`)

1. **Chances after adjustment.** Every bar is searched and later checked on the calibrated
   chances, the same numbers Nox shows (no more "17% here, 14% there"). Calibrated chances exist
   from 2019/20, so the search seasons are 2019/20-2022/23 (4), the unseen seasons 2023/24-2025/26
   (3), as in the earlier `--calibrated` runs.
2. **All five leagues.** Groups: all leagues together, and each of E0, I1, SP1, D1, F1 (6 groups)
   x 2 bet types (match winner, over/under 2.5) = **12 searches**.
3. **A real luck control.** 200 shuffles instead of 1 (below).

Everything else as before: windows start at 50% or higher (Harsh, ADR 0015), are 2-30 points
wide in 1-point steps, Bet365 prices from football-data, flat stake 100, every outcome inside a
window is a bet (above 50% that is always the model's pick).

## Part A: proof (same as ADR 0014/0015)

Per search: the best window on the search seasons (100+ bets for one league, 200+ for all
leagues) is tested on the unseen seasons. **PROVEN** only if the unseen return is above zero and
its bootstrap interval at 1 - 0.05/12 = 99.58% is above zero.

## Part B: candidates (the way the paused bars were picked, made stricter)

Per group: every window is scored on both periods (100+ bets in the search seasons, 60+ unseen;
200 / 120 for all leagues). A window is a candidate when it made money in **both**; candidates are
ranked by the weaker of its two returns.

Luck control: the model's chances are shuffled between matches of the same league and season
(a model that knows nothing), and the number of windows that made money in both periods is
counted, **200 times**. The group passes only if shuffles reach the real count in **5% or fewer**
of the 200. In a group that passes, the **rank-1 window is the new golden bar**. A group that
fails gets no bar, whatever its windows earned.

## Part C: 2026/27 so far (reported, never used to choose)

Each chosen window is run on 2026/27 to date (calibrated with maps fitted on 2018/19-2025/26
only), Bet365 prices. Reported for honesty. Too few matches to keep or drop a bar.

## What goes live

* Part A PROVEN windows go live as golden bars, labelled proven.
* Otherwise the Part B rank-1 windows of the groups that pass go live, labelled **UNPROVEN**
  (both periods were used to choose them). Judged at 200 settled picks: kept only if the
  return is above zero then.
* If both bet types come out empty, the two bars stay off.
* Correct score is not part of this search (no historical prices exist, ADR 0031).
* Asian handicap (football-data has 10 seasons of prices) and Stake prices (OddsPapi) are
  separate searches with their own pre-registration (ADR 0034, 0035), not this one.


## Result (run 2026-12-06, `football-edge golden-search`, reports/golden_xg/verdict.md)

**No golden bar for match winner or over/under 2.5.** Both bars stay off.

* Part A: none of the 12 searches proven. The best search windows mostly lost on the unseen
  seasons (e.g. Serie A winner 54-57%: +21.2% then -6.8%; Serie A over/under 53-55%: +7.0% then
  -13.7%).
* Part B: no group beat luck. Closest: La Liga match winner 62-67% (+9.6% search, +10.7% unseen,
  111 windows made money in both; shuffles reached that in 6% of 200, bar 5%). It fails; the bar
  is not moved after seeing it.
* What the 200 shuffles showed: luck alone produces anywhere from 0 to over 200 "made money in
  both" windows in one league. The old bars were picked with a single shuffle, which could not
  show this. So the paused bars were most likely luck as well.

Live: `golden_bar` and `golden_ou` stay paused (config). Their old logs stay and still settle.
The correct-score bar is unchanged. Next places to look for a real edge: Asian handicap
(ADR 0034) and Stake prices (ADR 0035).


## Amendment 1: Harsh's wider search (pre-registered 2026-12-06, 20:45 IST, before running)

Harsh: start windows at 40%, let them run as wide as up to 100%, step 1 point, and judge a window
on 50+ matches. Written down before the run; it is a **second, separate search**, and the last
one on these seasons for these two bet types (more variations on the same data would only find
luck).

Changes from the rules above, nothing else:
* windows start at 40%, 41%, ... ; width 2 points up to whatever reaches 100%;
* minimum 50 bets in the search seasons and 50 in the unseen seasons, for every group (all
  leagues and each league);
* Part A interval stays at 99.58% (12 searches).

Same two tests (Part A proof, Part B 200-shuffle luck control at 5%) and same use. The luck
control is run under these same rules, so it already counts the extra windows and the smaller
samples.

### Amendment 1: result (run 2026-12-06, `football-edge golden-search --wide`, reports/golden_xg_wide)

**Nothing again.** Part A: none of 12 proven; the best search windows got smaller and hotter
(+10% to +23% on 50-150 bets) and then lost on the unseen seasons in 10 of 12. Part B: no group
beat luck. La Liga match winner 62-67% was again the closest (luck reached it in 8%, bar 5%).
With the smaller minimum, luck's range got wider (up to 448 "made money in both" windows in one
league), which is why smaller windows do not help. The two bars stay off; this was the last
search on these seasons for these bet types.
