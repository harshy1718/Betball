# Expected goals from Understat (ADR 0032, amended)

xG coverage: 18,003 of 18,011 played matches 2015/16-2024/25 (100.0%); by league {'D1': 0.9997, 'E0': 1.0, 'F1': 0.9997, 'I1': 0.9984, 'SP1': 1.0}.

Per match: match result + over/under 2.5 + both-score log loss, lower is better, each model with its own five-number calibration, seasons 2020/21-2024/25. Interval: 97.5% (Bonferroni for 2), blocks = league x week.

| Challenger | xg_weight (tuned) | Matches | Live model | Challenger | Difference | 97.5% interval | Verdict |
|---|---|---|---|---|---|---|---|
| X: xG instead of shots | 0.50 | 8,982 | 2.34769 | 2.34346 | -0.00423 | -0.00618 to -0.00229 | PASS |
| Y: xG on top of shots | 0.25 | 8,982 | 2.34769 | 2.34370 | -0.00399 | -0.00532 to -0.00262 | PASS |

Difference by season (challenger - live model):

- X: xG instead of shots: 2020: -0.00513, 2021: -0.00141, 2022: -0.00240, 2023: -0.00692, 2024: -0.00544
- Y: xG on top of shots: 2020: -0.00398, 2021: -0.00298, 2022: -0.00307, 2023: -0.00547, 2024: -0.00451

**PASS: X: xG instead of shots (xg_weight 0.50). It can go live only with a daily xG source and after the live record's first checkpoint (ADR 0032).**
