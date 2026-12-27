# 02 Split protocol

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 02 (src/fraud/stages/s02_splits.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

## Periods

| period | earlier name | days | rows | fraud | fraud rate |
|---|---|---|---|---|---|
| train | train | days 5–7 | 1,311,225 | 778 | 0.06% |
| tune | eval_1 | days 8–10 | 1,228,723 | 799 | 0.07% |
| calibrate | eval_2 | days 11–13 | 1,176,235 | 786 | 0.07% |
| test | held_out | days 14–16 | 1,202,642 | 822 | 0.07% |

- **train**: fit the models
- **tune**: choose hyperparameters (inside the folds)
- **calibrate**: calibration, thresholds, choosing between models
- **test**: the one-time final test

## Hyperparameter folds

| fold | train on | validate on |
|---|---|---|
| 1 | days 5–7 | days 8–10 |
| 2 | days 5–8 | days 9–10 |

Check days inside the calibration period: **day 13** (calibration and thresholds fitted on the period's earlier days are measured on it, out of sample).

## Final-test rule (fixed now, before any model is trained)

> V3 replaces V2 only if its days 14-16 PR-AUC is significantly higher (paired bootstrap, 95%) AND its cost at the approved thresholds is not significantly higher than V2's at its deployed thresholds. Otherwise V2 stays deployed.

Protocol status: **already frozen on 2026-12-27T15:23:13+00:00, unchanged** (`results/paysim/splits.json`).
