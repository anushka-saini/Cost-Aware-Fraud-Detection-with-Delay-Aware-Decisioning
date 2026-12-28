# 08 Robustness

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 08 (src/fraud/stages/s08_robustness.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

## Drift against the training period

| period | status | score PSI | largest input PSI | review rate | block rate |
|---|---|---|---|---|---|
| tune | warning | 0.0016 | destination_transactions_last_7d 0.176, destination_transactions_last_24h 0.068, hour_sin 0.012 | 2.78% | 0.05% |
| calibrate | alert | 0.0019 | destination_transactions_last_24h 0.262, destination_transactions_last_7d 0.164, destination_balance_error 0.010 | 2.76% | 0.05% |
| test | alert | 0.0023 | destination_transactions_last_7d 0.535, destination_transactions_last_24h 0.408, destination_balance_error 0.012 | 2.71% | 0.05% |

PSI above 0.25 raises an alert, from 0.1 a warning. Rates alert outside 0.5x to 2x the rate observed on the calibration period.

Novelty share (expected 1.00%): tune 0.68%, calibrate 1.00%, test 0.72%.

## Stress test

Shifted: origin_balance_error, destination_balance_error, on test (days 14–16).

| shift | by | PR-AUC | cost | fraud let through | PSI alert |
|---|---|---|---|---|---|
| none |  | 0.8730 | 32,586.00 | 0 | – |
| multiply | 1.5000 | 0.8725 | 32,938.00 | 0 | no |
| add | 500 | 0.8448 | 15,141,745.36 | 113 | yes |
| add | 1,000 | 0.8449 | 15,141,760.36 | 113 | yes |
| add | 2,500 | 0.8445 | 15,141,784.36 | 113 | yes |
| add | 5,000 | 0.8434 | 15,141,866.36 | 113 | yes |
| add | 10,000 | 0.8411 | 15,441,223.18 | 114 | yes |

## Ablation and label delay

Model v3 is frozen, so these are not re-run on PaySim. The model v2 study's recorded results (`results/metrics.json`, sections `balance_feature_study` and `rolling_retraining`): removing the balance features (origin_balance_error, destination_balance_error, destination_balance_is_zero) took held-out PR-AUC from 0.8632 to 0.5028, with 38.58% of legitimate traffic sent to review. The label-delay study is summarised in `results/rolling_retraining/summary.md`.
