# Model card: PaySim mobile-money simulator

*Written by `fraud run --dataset paysim --stage 10 (src/fraud/stages/s10_package.py)` from `results/paysim/metrics.json`.*

## Model

- Family: **lightgbm**, 5 seeds averaged; calibration: platt.

- Thresholds: review at probability ≥ 0.000316228, block at ≥ 0.71 (lowest worst-case cost if calibrated odds are off by up to ×2).

- Registry: fraud_scorer v3

## Data

- 6,362,620 transactions, 8,213 fraud (0.13%); adapter `paysim`. Licence: CC BY-SA 4.0.

- Periods: train days 5–7 (1,311,225 rows, 778 fraud); tune days 8–10 (1,228,723 rows, 799 fraud); calibrate days 11–13 (1,176,235 rows, 786 fraud); test days 14–16 (1,202,642 rows, 822 fraud).

## Results on the test period (run once)

| measure | value |
|---|---|
| PR-AUC [95% CI] | 0.8730 [0.8474, 0.8927] |
| ROC-AUC [95% CI] | 0.9990 [0.9987, 0.9992] |
| total cost | 32,586.00 |
| fraud let through | 0 |
| legitimate sent to review | 2.69% |
| wrongful blocks | 3 |

Verdict under the pre-written rule: lightgbm meets the rule: it replaces v2_deployed.

## What it relies on

Largest average contributions on fraud: origin_balance_error, time_of_day, type_PAYMENT, destination_amount_deviation, destination_balance_is_zero.

## Costs

A missed fraud costs its amount, a wrongful block 5, a review 1. These are illustrative, not real business costs.

## Limitations

- See the robustness report (stage 08) for drift and the stress test; the review threshold's distance to the cost cliff is in stage 06.

- PaySim is a simulator; the strongest inputs read its balance bookkeeping. See `docs/MODEL_CARD.md` for the full model v3 card.
