# 06 Decisions

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 06 (src/fraud/stages/s06_decisions.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Model: **lightgbm**. Calibration: **platt** (isotonic rejected: its check-day zero-region margin is x1.54, below the x2 the thresholds must survive). Threshold rule: lowest worst-case cost when the calibrated odds are scaled anywhere from 1/2x to 2x.

| operating point | review ≥ | block ≥ | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| safe (deployed rule) | 0.000316228 | 0.71 | 32,519.00 | 0 | 2.75% | 4 |
| cheapest (no margin) | 0.000679527 | 0.735 | 30,112.00 | 0 | 2.55% | 3 |
| block_nothing | 2 | 2 | 1,126,005,468.73 | 786 | 0.00% | 0 |
| review_everything | 0 | 2 | 1,176,235.00 | 0 | 100.00% | 0 |
| v2_deployed | 0.000146092 | 0.775 | 33,839.00 | 0 | 2.86% | 7 |

These costs are in sample: the thresholds were chosen on the same days.

## Distance to the cost cliff

The lowest-scoring fraud that is still caught has probability 0.00068581. Every score could shrink by **×2.17** (in odds) before it slipped under the review threshold; just past that point the cost is 566,697.41 instead of 32,519.00.

## Out of sample: fitted on the other days, cost on day 13

| model | calibration | cost | fraud let through | legit reviewed | wrongful blocks | frauds given 0 |
|---|---|---|---|---|---|---|
| proposed | isotonic | 9,092.00 | 0 | 2.27% | 0 | 0 |
| proposed | platt | 9,826.00 | 0 | 2.46% | 0 | 0 |
| v2_deployed | isotonic | 9,361.00 | 0 | 2.34% | 1 | 0 |
| v2_deployed | platt | 10,264.00 | 0 | 2.56% | 1 | 0 |
