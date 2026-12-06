# 0032 Expected goals (xG) from Understat: pre-registered test

Status: pre-registered 2026-12-01, before any xG data was downloaded or any model fitted.
Amended 2026-12-06 (data source and test window, see "Amendment"), still before any model was
fitted with xG or any result was seen. Result to be appended.

## Why

Team ratings are learned from goals blended with shot-based goals (shots on target x the league's
goals per shot on target, `shots_weight` 0.25). Every shot on target counts the same: a 30-yard
shot equals a tap-in. Expected goals (xG) value each shot by how likely it was to go in, so a
team's xG should say more about its next match than its goals or shot counts.

Everything else we tried that needed no new data failed (ADRs 0010, 0021, 0022, 0023, 0025,
0026, 0027). xG is new data. Understat publishes match xG for exactly our five leagues from
2014/15, free. (FBref's free xG ended in January 2026.)

## Data (fixed now)

* Source: understat.com league pages (EPL, Serie_A, La_liga, Bundesliga, Ligue_1), seasons
  2014/15 to now, match xG for home and away. Saved unchanged under `data/raw/understat/`.
* Team names are matched to ours by fixture: same league, date within one day, same final score.
  Each Understat name takes the name it matches most often. Matches are then joined on league,
  season, home and away.
* **Coverage gate (before any model is fitted):** at least 97% of our played matches 2014/15 to
  now must get xG. If not, the matching is fixed first; no result is looked at.
* xG is a fact about a match after it is played, exactly like shots: it is used only for past
  matches when fitting, and removed from a match before it is predicted.

## The challengers (fixed now)

The locked model (`dixon_coles`, xi 0.0025, ridge 1.0, rho and everything else unchanged), with
the learning target per side changed to a blend of goals, shot-based goals and xG-based goals
(xG x the league's goals per xG, from the training matches):

* **X. xG instead of shots:** `shots_weight` 0, `xg_weight` tuned over {0.25, 0.5, 0.75}.
* **Y. xG on top of shots:** `shots_weight` 0.25, `xg_weight` tuned over {0.25, 0.5}.

A match without xG falls back to the rest of the blend (its xG share goes to goals).

## Tuning (fixed now)

As every earlier setting: weekly walk-forward on 2018/19-2019/20 only, match-result log loss,
best value locked per challenger before the test seasons are scored.

## Decision rule (fixed now)

Champion: the live chain, Dixon-Coles weekly walk-forward plus the five-number calibration
(ADR 0020) fitted season by season on earlier seasons. Each challenger is refitted on every
weekly fold 2018/19-2026/27 and gets its own five-number calibration fitted the same way. Score
per match: match result + over/under 2.5 + both-score log loss, same matches. A challenger
passes only if both:

1. 2020/21-2025/26: the difference is below zero with the block-bootstrap interval (league x
   week) entirely below zero at **97.5%** (95% Bonferroni for 2 challengers);
2. 2026/27 so far: the difference is below zero (point estimate).

If both pass, the better on 2020-26 is taken.

## Amendment (2026-12-06, before any result)

understat.com has shown only a maintenance page since at least 1 Dec 2026. The same Understat
data is archived by the worldfootballR project as shot-level files on GitHub
(`JaseZiv/worldfootballR_data`, release `understat_shots`, one file per league). Each match's xG
is the sum of its shots' xG per side. The archive is complete for 2014/15 to 2024/25 and stops in
September 2025, so:

* **Data:** the archive's files are saved unchanged in `data/raw/understat_archive/` (with their
  sha256); match xG is built from them. Seasons 2025/26 onwards have no xG.
* **Coverage gate:** 97% of our played matches 2015/16 to 2024/25 (our data starts in 2015/16).
* **Test window:** rule 1 is scored on **2020/21-2024/25** instead of 2020/21-2025/26. Rule 2
  (2026/27 so far) is dropped: there is no xG to fit with. Each challenger is refitted on the
  weekly folds 2018/19-2024/25 only.
* **Everything else is unchanged:** challengers, tuning, the 97.5% interval, calibration.
* **If it passes:** it cannot go live until a daily xG source exists (Understat back, or another
  source checked against Understat's numbers first). A pass would make that worth solving.

## If it passes

* Not switched on mid-record. The live record keeps the current model to its first checkpoint
  (about 300 graded matches, mid-January 2027); the switch happens after that, as a new chapter
  of the record, with the model version shown.
* Before going live: the daily run must download xG and the join must work for the current
  season; calibration (ADR 0020), confidence labels and the best-market list (ADR 0029) are
  refitted on the new model's walk-forward predictions.

## If it fails

The live model stays. `xg_weight` stays in the code, off (0), with its tests.

## Result (2026-12-06)

Coverage gate passed: 18,003 of 18,011 played matches 2015/16-2024/25 got xG (99.96%); every
Understat name matched. Tuning (2018/19-2019/20, match-result log loss): X best at xg_weight 0.50
(0.97948; 0.25: 0.98097, 0.75: 0.97964); Y best at 0.25 (0.97981; 0.50: 0.97989).

2020/21-2024/25, 8,982 matches, three-market log loss per match, each with its own calibration:

| Challenger | Live model | Challenger | Difference | 97.5% interval | Verdict |
|---|---|---|---|---|---|
| X: xG instead of shots (0.50) | 2.34769 | 2.34346 | -0.00423 | -0.00618 to -0.00229 | PASS |
| Y: xG on top of shots (0.25) | 2.34769 | 2.34370 | -0.00399 | -0.00532 to -0.00262 | PASS |

Both are better in every one of the five seasons (X: -0.0051, -0.0014, -0.0024, -0.0069,
-0.0054). Checks: every scored row's goals agree with the match table (rows aligned), and no xG
column reaches the predicted match. **X is taken: xG instead of shots, xg_weight 0.50.** This is
the first model change since the calibration (ADR 0020) to pass a pre-registered test.

**Not live yet.** The live model needs xG for every recent match, and the archive stops in
September 2025 (with the model's decay, the last 15 months carry most of the weight). Going live
needs, in order: (1) a source for 2025/26 and 2026/27 xG; (2) the daily download; (3) refitted
calibration, confidence labels and best-market list; (4) the switch after the live record's first
checkpoint. Source: Understat when it returns (same xG). If it is still down on 10 Jan 2027, FotMob
(Opta xG) is the fallback, and it must first be checked against Understat on the seasons both
cover, with the test re-run on it before any switch.

## Second amendment (2026-12-06): FotMob for the missing seasons (before any FotMob data)

Understat has been down since at least 1 Dec 2026 and may not return. The archive has no xG
after September 2025, so the passed model cannot go live without another source. FotMob shows
Opta's match xG; its public pages carry it (its JSON API answers 404). Opta's xG is a different
model from Understat's (e.g. Arsenal 3-1 Man United, 3 Sep 2023: FotMob 2.27-0.94, Understat
1.91-0.98), so it is checked before use. All of this is fixed now, before any FotMob number is
seen:

* **Data:** FotMob match xG for 2023/24-2026/27 (`football-edge fotmob-download`), one small JSON
  per finished match in `data/raw/fotmob/`. Names matched to ours by fixture, as for Understat.
* **Agreement gate (2023/24-2024/25, matches both sources have):** the correlation of team-match
  xG (home and away values pooled) between FotMob and Understat must be **at least 0.90**. If not,
  FotMob is not used without a full new test on its own data.
* **Scale:** per league, s = Understat xG total / FotMob xG total on those two seasons. From
  2025/26 on, the model's xG is FotMob xG x s; up to 2024/25 it stays Understat.
* **Confirmation (challenger X, xg_weight 0.50 locked, no re-tuning):**
  1. the test re-run with FotMob x s **replacing** Understat for 2023/24-2024/25: 2020/21-2024/25
     difference below zero with the 97.5% interval entirely below zero, and 2023/24 and 2024/25
     each below zero;
  2. the dropped rule 2 returns: with FotMob x s for 2025/26 on, the difference over
     2025/26-2026/27 so far is below zero (point estimate).
  Both must hold before the switch.


## Second amendment: result (2026-12-06)

FotMob data: 5,887 finished matches 2023/24-2026/27 (to 6 Dec 2026), xG missing for 1. Every
FotMob team name matched ours by fixture.

* **Agreement gate: PASS.** 3,495 matches both sources have (2023/24-2024/25):
  team-match xG correlation **0.937** (bar 0.90); by league
  {'D1': 0.937, 'E0': 0.939, 'F1': 0.934, 'I1': 0.931, 'SP1': 0.94}.
* **Scale** (Understat / FotMob totals on those seasons): {D1: 1.1130, E0: 1.1067, F1: 1.1004, I1: 1.1171, SP1: 1.1051}.
  FotMob's xG runs about 10-12% below Understat's.
* **Confirmation 1: PASS.** FotMob x s in place of Understat for 2023/24-2024/25, challenger X
  (xg_weight 0.50, locked): 2020/21-2024/25, 8,982 matches, live model 2.34769,
  challenger 2.34311, difference **-0.00458**, 97.5% interval
  -0.00643 to -0.00271; 2023/24 -0.00763, 2024/25
  -0.00652 (both below zero, as required).
* **Confirmation 2 (rule 2 restored): PASS.** Understat to 2024/25, FotMob x s from 2025/26:
  2025/26-2026/27 (to 23 Nov 2026), 2,300 matches, live model 2.34745,
  challenger 2.34480, difference **-0.00265** (2025/26 -0.00120,
  2026/27 so far -0.00729).

**Decision: xG goes live as planned**, after the live record's first checkpoint (mid-January
2027), with: xG = Understat archive to 2024/25 and FotMob x s from 2025/26; xg_weight 0.50,
shots_weight 0; the daily run downloads the new FotMob matches before predicting; calibration,
confidence labels and the best-market list refitted on the new model first.


## Third amendment: go live now, not mid-January (2026-12-06)

Harsh asked why wait. The wait was only to close the live record's first chapter on one model.
Every live record row carries `model_commit` and `params_sha`, so the record splits cleanly at
the switch: chapter 1 (shots model, to 6 Dec 2026) and chapter 2 (xG model, from the first
prediction after the switch). Chapter 1 stays as it is and is never deleted; its checkpoint is
judged on its own rows. Nothing about the test changes. Decision: switch on 6 Dec 2026.

## Go-live (2026-12-06)

* `configs/default.yaml`: dixon_coles `xg_weight 0.5`, `shots_weight 0`; the old settings kept as
  `dixon_coles_shots`; new `xg:` section (fotmob_from 2025, the scale above).
* `football-edge build-xg` writes data/processed/xg.parquet; `load_matches` attaches it when
  xg_weight > 0. The daily run downloads this season's new FotMob matches, then rebuilds it.
  A match seen in its first 3 days without FotMob xG is not saved, so it is fetched again.
* data/raw/understat_archive/matches.csv: the match xG from the archived .rds files (same
  numbers), so a machine without pyreadr can build the table.
* Live table coverage: every season 2015/16-2026/27 at 99.6% or more (2026/27: 100%).
* Walk-forward predictions 2018/19-2025/26 and 2026/27 regenerated with the xG model; they equal
  the test's challenger X to 6 decimals (max difference 5e-7). Calibration refitted
  (`football-edge calibrate`: goals ADOPTED, cards ADOPTED, rho -0.0452), then
  `build-confidence`.

**Honest note.** Before calibration the xG model's match-winner chances are *worse* than the old
model's (raw 1X2 log loss +0.0088 a match, 2018/19-2025/26): its numbers come out bent. After
each model's own calibration it is better on every market (2020/21-2024/25: 1X2 -0.0033,
over/under 2.5 -0.0007, both score -0.0003), which is what the pre-registered test measured and
what Nox shows. Consequence: the golden winner and over/under bars, which use chances *before*
adjustment (ADR 0031), were found on the old model's numbers and do not carry over. They are
searched again in ADR 0033; until then they are paused.
