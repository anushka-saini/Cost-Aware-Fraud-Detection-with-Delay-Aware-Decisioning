# Model card: IEEE-CIS Fraud Detection (Vesta)

*Written by `fraud run --dataset ieee_cis --stage 10 (src/fraud/stages/s10_package.py)` from `results/ieee_cis/metrics.json`.*

## Model

- Family: **lightgbm**, 5 seeds averaged; calibration: platt.

- Thresholds: review at probability ≥ 0.00625635, block at ≥ 0.78 (lowest worst-case cost if calibrated odds are off by up to ×2).

- Registry: models/registry/fraud_scorer/ieee_cis/v1

## Data

- 590,540 transactions, 20,663 fraud (3.50%); adapter `ieee_cis`. Licence: Kaggle competition rules: non-commercial use only, no redistribution.

- Periods: train days 1–91 (319,934 rows, 10,882 fraud); tune days 92–121 (97,625 rows, 3,839 fraud); calibrate days 122–151 (83,655 rows, 2,828 fraud); test days 152–182 (89,326 rows, 3,114 fraud).

## Results on the test period (run once)

| measure | value |
|---|---|
| PR-AUC [95% CI] | 0.3702 [0.3547, 0.3869] |
| ROC-AUC [95% CI] | 0.8485 [0.8420, 0.8555] |
| total cost | 74,540.54 |
| fraud let through | 137 |
| legitimate sent to review | 69.48% |
| wrongful blocks | 28 |

Verdict under the pre-written rule: lightgbm meets the rule: it replaces rule_engine.

## What it relies on

Largest average contributions on fraud: cat_card6, shared_P_emaildomain_senders_before, D2, amount, shared_addr1_senders_before.

## Costs

A missed fraud costs its amount, a wrongful block 5, a review 1. These are illustrative, not real business costs.

## Limitations

- See the robustness report (stage 08) for drift and the stress test; the review threshold's distance to the cost cliff is in stage 06.
