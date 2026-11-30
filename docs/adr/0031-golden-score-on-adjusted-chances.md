# 0031 Correct-score golden pick on the adjusted chances

Status: accepted, 2026-12-01.

## Problem

Harsh saw the match page's score chart give 1-1 at 14% while the golden pick showed 17%. The chart
reads the adjusted (calibrated, ADR 0020) score grid; the golden pick read the raw grid, because
the golden bars were searched on raw chances. Calibration moves score chances by a few points and
can change which score is likeliest. Examples from the 30 Nov slate:

| Match | Golden pick (raw) | Chart's top score (adjusted) |
|---|---|---|
| Espanyol v Getafe | 1-0, 16.9% | 1-1, 14.3% |
| Getafe v Valencia | 0-0, 17.4% | 1-1, 15.0% |
| Napoli v Lecce | 1-0, 15.6% | 2-0, 13.9% |

## Decision

- **Correct-score golden bar:** the likeliest score and its chance now come from the adjusted grid,
  so the pick always matches the chart. The 12% bar was never tested against prices on either
  scale, so no tested rule is broken. The adjusted chances are the more accurate ones (ADR 0020
  passed, correct score included). The per-league break-even prices (`golden_cs.min_odds`) were
  measured on the raw 12%+ picks, 2020-26; they stay as the guide until the live log replaces them.
  The golden-score log (6 picks, all on the raw scale) restarts its count at 1 Dec 2026 for
  judging.
- **Match-winner and over/under golden bars:** unchanged, still on raw chances, because those
  windows WERE searched and checked on raw chances. The site and the prediction card now label
  their number "before adjustment", so a gap to the adjusted chance shown elsewhere is explained.
