# 02 Split protocol

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 02 (src/fraud/stages/s02_splits.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

## Periods

| period | earlier name | days | rows | fraud | fraud rate |
|---|---|---|---|---|---|
| train | train | days 1–91 | 319,934 | 10,882 | 3.40% |
| tune | tune | days 92–121 | 97,625 | 3,839 | 3.93% |
| calibrate | calibrate | days 122–151 | 83,655 | 2,828 | 3.38% |
| test | test | days 152–182 | 89,326 | 3,114 | 3.49% |

- **train**: fit the models
- **tune**: choose hyperparameters (inside the folds)
- **calibrate**: calibration, thresholds, choosing between models
- **test**: the one-time final test

## Hyperparameter folds

| fold | train on | validate on |
|---|---|---|
| 1 | days 1–91 | days 92–121 |
| 2 | days 1–106 | days 107–121 |

Check days inside the calibration period: **days 145–151** (calibration and thresholds fitted on the period's earlier days are measured on it, out of sample).

## Final-test rule (fixed now, before any model is trained)

> The proposed model replaces the best hand-written rule only if, on the test period, its total cost at the thresholds approved in stage 06 is significantly lower than the rule's (paired bootstrap over transactions, 95%). PR-AUC is reported with its interval but does not decide.

Protocol status: **frozen now** (`results/ieee_cis/splits.json`).
