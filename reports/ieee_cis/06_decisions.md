# 06 Decisions

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 06 (src/fraud/stages/s06_decisions.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Model: **lightgbm**. Calibration: **platt**. Threshold rule: lowest worst-case cost when the calibrated odds are scaled anywhere from 1/2x to 2x.

| operating point | review ≥ | block ≥ | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| safe (deployed rule) | 0.00625635 | 0.78 | 71,108.01 | 108 | 67.55% | 17 |
| cheapest (no margin) | 0.00952085 | 0.78 | 70,977.58 | 197 | 52.18% | 17 |
| block_nothing | 2 | 2 | 450,144.88 | 2,828 | 0.00% | 0 |
| review_everything | 0 | 2 | 83,655.00 | 0 | 100.00% | 0 |

These costs are in sample: the thresholds were chosen on the same days.

## Distance to the cost cliff

The lowest-scoring fraud that is still caught has probability 0.00626325. Every score could shrink by **×1.00** (in odds) before it slipped under the review threshold; just past that point the cost is 71,202.96 instead of 71,108.01.

## Out of sample: fitted on the other days, cost on days 145–151

| model | calibration | cost | fraud let through | legit reviewed | wrongful blocks | frauds given 0 |
|---|---|---|---|---|---|---|
| proposed | isotonic | 17,738.04 | 16 | 79.09% | 1 | 1 |
| proposed | platt | 16,615.94 | 21 | 71.10% | 3 | 0 |
