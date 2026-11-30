# Tennis surface Elo (ADR 0030)

Scored: 2025-2026, completed tour-level matches, ATP + WTA: 9,885. Log loss per match (lower is better).

| Model | All | ATP | WTA | Accuracy |
|---|---|---|---|---|
| Surface Elo (the model) | 0.6247 | 0.6296 | 0.6196 | 65.2% |
| Overall-only Elo | 0.6290 | 0.6343 | 0.6235 | 64.9% |
| Ranking baseline | 0.6273 | 0.6269 | 0.6276 | 64.0% |
| Closing market (9,884 with odds) | 0.5877 | 0.5929 | 0.5823 | 68.3% |

Rule 1, Elo beats ranking: difference -0.0026 (95% -0.0093 to +0.0044): **FAIL**.
Rule 2, honest: calibration slope 0.773 (needs 0.90-1.10): **FAIL**.

Secondary: Elo minus market on the same matches +0.0370 per match.

By surface (Elo / market log loss):

- Clay: 0.6211 / 0.5801 (2,633 matches)
- Grass: 0.6306 / 0.5981 (1,162 matches)
- Hard: 0.6251 / 0.5890 (6,089 matches)

**FAIL: stop and report.**
