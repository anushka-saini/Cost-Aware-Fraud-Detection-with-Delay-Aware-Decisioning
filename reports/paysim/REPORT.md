# PaySim mobile-money simulator: the analysis


Assembled from the ten stage reports in `reports/paysim/` by `fraud report --dataset paysim`. Every number is in `results/paysim/metrics.json` with the stage that produced it.


> **Frozen dataset.** Model v3 is final on PaySim. Its held-out days were scored once (6 Nov 2026); nothing is retrained, retuned or retested. Stages 05-07 rebuild model v3's numbers from its saved models to check the pipeline reproduces them; see [REPRODUCTION.md](REPRODUCTION.md).


## Contents


1. [Data audit](#01-data-audit): What is in the data, what is broken, which period is usable?

2. [Split protocol](#02-split-protocol): Which days train, tune, calibrate and test?

3. [Features](#03-features): What inputs, built only from the past?

4. [Baselines](#04-baselines): What do rules and trivial policies achieve?

5. [Models](#05-models): Which model families, tuned fairly?

6. [Decisions](#06-decisions): Calibration and cost thresholds with a safety margin

7. [Final test](#07-final-test): One-time test under a pre-written rule

8. [Robustness](#08-robustness): Drift, stress tests, ablations, label delay

9. [Explanations](#09-explanations): What the model relies on, where it fails

10. [Packaging](#10-packaging): Model bundle + model card



## 01 Data audit

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 01 (src/fraud/stages/s01_audit.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

### Size

|  | value |
|---|---|
| rows | 6,362,620 |
| fraud | 8,213 |
| fraud rate | 0.13% |
| duplicate rows (standard columns) | 0 |
| zero amounts | 16 |
| negative amounts | 0 |
| median amount | 74,871.94 |
| median fraud amount | 441,423.44 |

### Which days are usable

Rule: a day is dense when it has at least 0.5 x the median day's rows (54,890.00 rows). Longest run of dense days: **days 5–16**. The config's periods cover days 5–16 (configured window: days 5–16). They sit inside the usable window.

![01_daily_volume](figures/01_daily_volume.png)

### Columns the adapter could fill

| standard column | present |
|---|---|
| timestamp | yes |
| day | yes |
| amount | yes |
| label | yes |
| type | yes |
| sender_id | yes |
| recipient_id | yes |
| sender_balance_before | yes |
| sender_balance_after | yes |
| recipient_balance_before | yes |
| recipient_balance_after | yes |

Feature groups: time_of_day **on**, type_one_hot **on**, sender_history **on**, recipient_history **on**, pair_novelty **on**, sender_balance **on**, recipient_balance **on**.

### Fraud by type

| type | rows | fraud |
|---|---|---|
| CASH_IN | 1,399,284 | 0 |
| CASH_OUT | 2,237,500 | 4,116 |
| DEBIT | 41,432 | 0 |
| PAYMENT | 2,151,495 | 0 |
| TRANSFER | 532,909 | 4,097 |

### Repeated ids

| id | distinct | rows whose id repeats | most rows for one id |
|---|---|---|---|
| sender_id | 6,353,307 | 0.29% | 3 |
| recipient_id | 2,722,362 | 64.44% | 113 |


## 02 Split protocol

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 02 (src/fraud/stages/s02_splits.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

### Periods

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

### Hyperparameter folds

| fold | train on | validate on |
|---|---|---|
| 1 | days 5–7 | days 8–10 |
| 2 | days 5–8 | days 9–10 |

Check days inside the calibration period: **day 13** (calibration and thresholds fitted on the period's earlier days are measured on it, out of sample).

### Final-test rule (fixed now, before any model is trained)

> V3 replaces V2 only if its days 14-16 PR-AUC is significantly higher (paired bootstrap, 95%) AND its cost at the approved thresholds is not significantly higher than V2's at its deployed thresholds. Otherwise V2 stays deployed.

Protocol status: **already frozen on 2026-12-27T15:23:13+00:00, unchanged** (`results/paysim/splits.json`).


## 03 Features

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 03 (src/fraud/stages/s03_features.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Builder: paysim (fraud.features). **16 model inputs.**

### Inputs

| feature | group | meaning | missing | PR-AUC alone (train) | flagged |
|---|---|---|---|---|---|
| amount | amount | the transaction amount | 0.00% | 0.1014 | no |
| destination_transactions_last_24h | recipient history | how often this recipient has received money recently | 0.00% | 0.0007 | no |
| destination_transactions_last_7d | recipient history | this recipient's weekly transaction activity | 0.00% | 0.0008 | no |
| destination_avg_previous_amount | recipient history | how this amount compares to what this recipient usually receives | 0.00% | 0.0008 | no |
| destination_amount_deviation | recipient history | this amount being unusual for this recipient's history | 0.00% | 0.1076 | no |
| destination_is_first_transaction | recipient history | this being the first transaction ever to this recipient | 0.00% | 0.0008 | no |
| origin_balance_error | balances | a mismatch in the sender's balance after this transaction | 0.00% | 0.0034 | no |
| destination_balance_error | balances | a mismatch in the recipient's balance after this transaction | 0.00% | 0.1164 | no |
| destination_balance_is_zero | balances | the recipient's account balance being zero | 0.00% | 0.0007 | no |
| hour_sin | time of day | the time of day | 0.00% | 0.2144 | no |
| hour_cos | time of day | the time of day | 0.00% | 0.0013 | no |
| type_CASH_IN | type | this being a cash-in transaction | 0.00% | 0.0008 | no |
| type_CASH_OUT | type | this being a cash-out transaction | 0.00% | 0.0007 | no |
| type_DEBIT | type | this being a debit transaction | 0.00% | 0.0006 | no |
| type_PAYMENT | type | this being a payment | 0.00% | 0.0009 | no |
| type_TRANSFER | type | this being a transfer | 0.00% | 0.0021 | no |

### Leakage checks

1. **Prefix rebuild** on the first 2,000,000 rows: model inputs that changed: **none**.

   Columns that are not model inputs but do use later rows (the check catches them): total_transactions (22,221 rows changed), total_transaction_amount (22,221 rows changed), avg_transaction_amount (22,221 rows changed).

2. **Batch vs online**: 2,000 sampled rows rebuilt through the serving path; largest difference 1.86e-09.

3. **Single-input scan** (PR-AUC above 0.95): none flagged.


The full rebuild from the raw CSV matches the cached table models v1-v3 trained on: **yes** (20 columns, 6,362,620 rows).


## 04 Baselines

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 04 (src/fraud/stages/s04_baselines.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Rules are designed on days 5–10 only. BLOCK when more than 80% of a rule's hits on the design days are fraud, otherwise REVIEW.

### Rules

- **paysim_flag** (BLOCK): the simulator's built-in flag
- **empties_account** (BLOCK): a TRANSFER or CASH_OUT whose amount equals the sender's whole balance (to the cent, balance above 0)
- **large_amount** (REVIEW): a TRANSFER or CASH_OUT of at least the cut-off amount
- **rule_engine** (highest of the three): the flag and the whole-balance rule with their tier, then the large-amount rule; each transaction gets the highest tier any rule gives

Cut-off found on the design days: **228,093.63** (100 candidates).

| rule | tier | period | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|---|
| paysim_flag | BLOCK | design | 2,292,809,670.92 | 1,575 | 0.13% | 0.00% | 0.00% |
| paysim_flag | BLOCK | calibrate | 1,125,468,844.32 | 785 | 0.13% | 0.00% | 0.00% |
| empties_account | BLOCK | design | 210,989,142.78 | 28 | 98.22% | 0.00% | 0.06% |
| empties_account | BLOCK | calibrate | 120,000,000.00 | 13 | 98.35% | 0.00% | 0.07% |
| large_amount | REVIEW | design | 52,882,521.19 | 550 | 65.12% | 16.24% | 0.00% |
| large_amount | REVIEW | calibrate | 27,056,713.36 | 285 | 63.74% | 16.05% | 0.00% |
| rule_engine | highest of the three | design | 546,382.83 | 4 | 99.75% | 16.20% | 0.06% |
| rule_engine | highest of the three | calibrate | 188,330.00 | 1 | 99.87% | 16.01% | 0.07% |

Best rule on the design days: **rule_engine**. It is scored on the test period in stage 07.

### Trivial policies (calibration period)

| policy | period | cost | fraud let through | review rate | block rate |
|---|---|---|---|---|---|
| allow_everything | calibrate | 1,126,005,468.73 | 786 | 0.00% | 0.00% |
| review_everything | calibrate | 1,176,235.00 | 0 | 100.00% | 0.00% |
| block_everything | calibrate | 5,877,245.00 | 0 | 0.00% | 100.00% |


## 05 Models

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 05 (src/fraud/stages/s05_models.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Every model is compared on the calibration period, 3 days (11, 12, 13). Hyperparameters were chosen on folds inside train + tune. "Better" and "worse" need a paired bootstrap win that survives a Holm correction across all models; anything else is "comparable".

| model | PR-AUC [95% CI] | check-day cost | vs lightgbm | vs v2_deployed |
|---|---|---|---|---|
| CatBoost | 0.8822 [0.8664, 0.9018] | 9,691.00 | comparable | significantly better |
| LightGBM | 0.8820 [0.8663, 0.9019] | 9,826.00 | reference | significantly better |
| XGBoost | 0.8798 [0.8644, 0.9004] | 18,380.00 | comparable | significantly better |
| Model v2 deployed (LightGBM, days 5-7) | 0.8749 [0.8588, 0.8945] | 10,264.00 | significantly worse | reference |
| LightGBM, model v2 settings, model v3 data setup | 0.8749 [0.8588, 0.8945] | 10,264.00 | significantly worse | comparable |
| MLP | 0.8529 [0.8341, 0.8764] | 32,805.00 | significantly worse | significantly worse |
| FT-Transformer | 0.8432 [0.8239, 0.8701] | 397,721.00 | significantly worse | significantly worse |
| ResNet-MLP | 0.8256 [0.8037, 0.8514] | 20,330.00 | significantly worse | significantly worse |
| Random Forest | 0.8008 [0.7771, 0.8281] | 20,448.00 | significantly worse | significantly worse |
| Logistic regression | 0.7838 [0.7598, 0.8113] | 51,458.66 | significantly worse | significantly worse |
| TabM | 0.6713 [0.6418, 0.6990] | 68,860.28 | significantly worse | significantly worse |
| Autoencoder (no labels, from model v2) | 0.0541 [0.0462, 0.0628] | 397,876.00 | significantly worse | significantly worse |
| Stacked ensemble (check day only) | 0.8728 [0.8339, 0.9076] | 11,735.00 | comparable | significantly better |

Check-day cost: calibration and thresholds fitted on the period's other days, cost measured on day 13 (out of sample).

**Proposed model: lightgbm** (reference: lightgbm).

Tuned reference against its simpler version: PR-AUC difference 0.0071 [0.0040, 0.0103].


## 06 Decisions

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

### Distance to the cost cliff

The lowest-scoring fraud that is still caught has probability 0.00068581. Every score could shrink by **×2.17** (in odds) before it slipped under the review threshold; just past that point the cost is 566,697.41 instead of 32,519.00.

### Out of sample: fitted on the other days, cost on day 13

| model | calibration | cost | fraud let through | legit reviewed | wrongful blocks | frauds given 0 |
|---|---|---|---|---|---|---|
| proposed | isotonic | 9,092.00 | 0 | 2.27% | 0 | 0 |
| proposed | platt | 9,826.00 | 0 | 2.46% | 0 | 0 |
| v2_deployed | isotonic | 9,361.00 | 0 | 2.34% | 1 | 0 |
| v2_deployed | platt | 10,264.00 | 0 | 2.56% | 1 | 0 |


## 07 Final test

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 07 (src/fraud/stages/s07_final_test.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Test period: 1,202,642 rows, 822 fraud.

*PaySim: this is model v3's one-time held-out test (run once, 6 Nov 2026), rebuilt from the saved models to check the pipeline reproduces it. It was not run again as a test and nothing was chosen from it.*

### The rule (written before the test)

> V3 replaces V2 only if its days 14-16 PR-AUC is significantly higher (paired bootstrap, 95%) AND its cost at the approved thresholds is not significantly higher than V2's at its deployed thresholds. Otherwise V2 stays deployed.

### Result

|  | PR-AUC [95% CI] | ROC-AUC [95% CI] | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| lightgbm (challenger) | 0.8730 [0.8474, 0.8927] | 0.9990 [0.9987, 0.9992] | 32,586.00 | 0 | 2.69% | 3 |
| v2_deployed (incumbent) | 0.8632 [0.8384, 0.8835] | 0.9989 [0.9986, 0.9991] | 33,744.00 | 0 | 2.79% | 3 |

- PR-AUC difference: 0.0098 [0.0057, 0.0149]
- Cost difference: -1,158.00 [-1,286.10, -1,026.92]

Conditions: pr_auc_significantly_higher **met**, cost_not_significantly_higher **met**.

**lightgbm meets the rule: it replaces v2_deployed.**

### Rules on the test period

| rule | tier | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|
| paysim_flag | BLOCK | 1,357,626,202.58 | 821 | 0.12% | 0.00% | 0.00% |
| empties_account | BLOCK | 180,000,000.00 | 19 | 97.69% | 0.00% | 0.07% |
| large_amount | REVIEW | 28,322,059.20 | 295 | 64.11% | 16.40% | 0.00% |
| rule_engine | highest of the three | 196,675.00 | 1 | 99.88% | 16.35% | 0.07% |
| lightgbm | model | 32,586.00 | 0 | 100.00% | 2.71% | 0.05% |

For scale: blocking nothing would cost 1,362,518,395.67; reviewing everything 1,202,642.00.


## 08 Robustness

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 08 (src/fraud/stages/s08_robustness.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

### Drift against the training period

| period | status | score PSI | largest input PSI | review rate | block rate |
|---|---|---|---|---|---|
| tune | warning | 0.0016 | destination_transactions_last_7d 0.176, destination_transactions_last_24h 0.068, hour_sin 0.012 | 2.78% | 0.05% |
| calibrate | alert | 0.0019 | destination_transactions_last_24h 0.262, destination_transactions_last_7d 0.164, destination_balance_error 0.010 | 2.76% | 0.05% |
| test | alert | 0.0023 | destination_transactions_last_7d 0.535, destination_transactions_last_24h 0.408, destination_balance_error 0.012 | 2.71% | 0.05% |

PSI above 0.25 raises an alert, from 0.1 a warning. Rates alert outside 0.5x to 2x the rate observed on the calibration period.

Novelty share (expected 1.00%): tune 0.68%, calibrate 1.00%, test 0.72%.

### Stress test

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

### Ablation and label delay

Model v3 is frozen, so these are not re-run on PaySim. The model v2 study's recorded results (`results/metrics.json`, sections `balance_feature_study` and `rolling_retraining`): removing the balance features (origin_balance_error, destination_balance_error, destination_balance_is_zero) took held-out PR-AUC from 0.8632 to 0.5028, with 38.58% of legitimate traffic sent to review. The label-delay study is summarised in `results/rolling_retraining/summary.md`.


## 09 Explanations

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 09 (src/fraud/stages/s09_explain.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

### What the model relies on (days 11, 12, 13)

Mean |SHAP| in log-odds over 786 frauds and a sample of 20,000 legitimate transactions.

| input | fraud rows | legitimate rows |
|---|---|---|
| origin_balance_error | 9.3826 | 1.2121 |
| time_of_day | 6.0920 | 0.2196 |
| type_PAYMENT | 2.4487 | 1.2109 |
| destination_amount_deviation | 2.3971 | 0.2210 |
| destination_balance_is_zero | 2.2558 | 0.2246 |
| destination_balance_error | 1.6856 | 0.3043 |
| type_TRANSFER | 1.4090 | 0.0447 |
| type_CASH_OUT | 0.8891 | 0.6821 |
| amount | 0.8161 | 0.2029 |
| destination_avg_previous_amount | 0.3393 | 0.1472 |
| destination_transactions_last_7d | 0.1609 | 0.1486 |
| destination_transactions_last_24h | 0.0634 | 0.0367 |
| destination_is_first_transaction | 0.0230 | 0.0083 |
| type_CASH_IN | 0.0031 | 0.0060 |
| type_DEBIT | 0.0019 | 0.0029 |

### Where it catches fraud, and where it fails (test period)

By type:

| group | rows | fraud | caught | fraud let through | review rate | block rate | wrongful blocks |
|---|---|---|---|---|---|---|---|
| CASH_IN | 265,721 | 0 | – | 0 | 0.01% | 0.00% | 0 |
| CASH_OUT | 423,925 | 411 | 100.00% | 0 | 7.04% | 0.05% | 3 |
| DEBIT | 8,563 | 0 | – | 0 | 8.63% | 0.00% | 0 |
| PAYMENT | 403,483 | 0 | – | 0 | 0.01% | 0.00% | 0 |
| TRANSFER | 100,950 | 411 | 100.00% | 0 | 1.90% | 0.41% | 0 |

By amount quartile (quartiles of all test amounts):

| group | rows | fraud | caught | fraud let through | review rate | block rate | wrongful blocks |
|---|---|---|---|---|---|---|---|
| Q1 | 300,661 | 31 | 100.00% | 0 | 2.71% | 0.00% | 0 |
| Q2 | 300,660 | 98 | 100.00% | 0 | 4.31% | 0.02% | 0 |
| Q3 | 300,660 | 164 | 100.00% | 0 | 2.86% | 0.03% | 1 |
| Q4 | 300,661 | 529 | 100.00% | 0 | 0.95% | 0.15% | 2 |

The frauds it scored lowest:

| group | amount | probability | tier |
|---|---|---|---|
| CASH_OUT | 63.80 | 0.000832922 | REVIEW |
| CASH_OUT | 17,216.14 | 0.000928527 | REVIEW |
| CASH_OUT | 42,483.97 | 0.00102051 | REVIEW |
| CASH_OUT | 6,392.08 | 0.00103655 | REVIEW |
| CASH_OUT | 30,467.69 | 0.00107466 | REVIEW |
| CASH_OUT | 2,784.51 | 0.00108287 | REVIEW |
| CASH_OUT | 36,942.13 | 0.00112399 | REVIEW |
| CASH_OUT | 14,279.89 | 0.0011298 | REVIEW |
| CASH_OUT | 40,359.75 | 0.00123061 | REVIEW |
| CASH_OUT | 48,266.80 | 0.0012466 | REVIEW |


## 10 Packaging

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 10 (src/fraud/stages/s10_package.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

The model card is in [MODEL_CARD.md](MODEL_CARD.md).

| check | result |
|---|---|
| bundle | fraud_scorer v3 |
| models in bundle / seeds in run | 5 / 5 |
| largest score difference | 0 |
| calibrator difference | 0 |
| thresholds same | yes |
| inputs same | yes |
| stored metrics match the record | yes |
| passed | yes |

