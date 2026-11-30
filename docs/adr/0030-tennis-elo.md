# 0030 Tennis (personal, paper only): surface Elo, pre-registered

Status: pre-registered 2026-11-26, before any rating was computed. Result appended.

## Why
Harsh wants tennis alongside football, for himself only (no public content, no betting language).
First question: can a simple, standard model give honest probabilities for tour-level matches?

## Data
tennis-data.co.uk season files, ATP 2013-2026 and WTA 2013-2026 (main tour: Grand Slams,
1000/500/250 events, Finals), downloaded 26 Nov 2026 into `data/raw/tennis/`. About 2,500 matches
per tour per season. Each file has the winner, loser, surface, round, best-of, ranks and closing
odds (average of bookmakers in every season; Pinnacle until 2025 only).

## Model (fixed now, values from the published tennis-Elo literature, nothing tuned)
* Elo per player, separately for ATP and WTA, everyone starts at 1500.
* K-factor shrinks with experience: K = 250 / (matches_played + 5) ^ 0.4.
* Two ratings per player: overall, and per surface (hard, clay, grass; carpet counted as hard).
* Prediction: average of the overall and the surface rating, P(A beats B) =
  1 / (1 + 10 ^ ((R_B - R_A) / 400)).
* Only completed matches update ratings and are scored (retirements, walkovers and the like are
  skipped). Matches are processed in date order; every prediction uses only earlier matches.
* 2013-2014 is burn-in (not scored).

## Baselines
1. **Ranking**: P from a logistic fit on log(rank of B) - log(rank of A), fitted on 2015-2024.
2. **Market**: the average closing odds with the margin removed (each side's 1/odds divided by
   their sum). Reported, not required to beat.

## Test (fixed now)
Scored on 2025 and 2026 (both tours together; per tour also reported). Log loss per match.
1. **Elo beats ranking**: difference (Elo minus ranking) below zero with its 95% bootstrap
   interval (blocks = tour x tournament week) entirely below zero.
2. **Honest**: calibration slope of Elo (logistic regression of the outcome on the Elo log-odds,
   favourite's side) between 0.90 and 1.10.
Both pass: build the daily tennis run (paper only). Either fails: stop and report.

Secondary, not part of the rule: Elo vs market, overall-only Elo vs blended, accuracy, by surface.

## Result
Run 2026-11-26 (`tennis-check`, reports/tennis/elo_check.md). 9,885 completed matches 2025-2026.

| Model | Log loss | Accuracy |
|---|---|---|
| Surface Elo (the model) | 0.6247 | 65.2% |
| Overall-only Elo | 0.6290 | 64.9% |
| Ranking baseline | 0.6273 | 64.0% |
| Closing market (average odds, margin removed) | 0.5877 | 68.3% |

* Rule 1, Elo beats ranking: -0.0026 (95% -0.0093 to +0.0044): **FAIL**.
* Rule 2, honest: calibration slope 0.773 (needs 0.90-1.10): **FAIL**. The Elo is overconfident:
  its favourites win less often than it says.
* The market is far ahead: 0.037 per match, about three times football's gap.

**FAIL: no daily tennis run.** Likely reasons (not tested): ratings built from tour-level matches
only (players' Challenger and ITF results are missing), and the literature K-factor is tuned for
the full match record. Any second attempt needs its own pre-registration.
