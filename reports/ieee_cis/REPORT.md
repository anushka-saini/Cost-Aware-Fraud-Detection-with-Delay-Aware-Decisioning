# IEEE-CIS Fraud Detection (Vesta): the analysis


Assembled from the ten stage reports in `reports/ieee_cis/` by `fraud report --dataset ieee_cis`. Every number is in `results/ieee_cis/metrics.json` with the stage that produced it.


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

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 01 (src/fraud/stages/s01_audit.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

### Size

|  | value |
|---|---|
| rows | 590,540 |
| fraud | 20,663 |
| fraud rate | 3.50% |
| duplicate rows (standard columns) | 62 |
| zero amounts | 0 |
| negative amounts | 0 |
| median amount | 68.77 |
| median fraud amount | 75.00 |

### Which days are usable

Rule: a day is dense when it has at least 0.5 x the median day's rows (3,049.50 rows). Longest run of dense days: **days 1–182**. The config's periods cover days 1–182. They sit inside the usable window.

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
| recipient_id | no |
| sender_balance_before | no |
| sender_balance_after | no |
| recipient_balance_before | no |
| recipient_balance_after | no |

Feature groups: time_of_day **on**, type_one_hot **on**, sender_history **on**, recipient_history **off**, pair_novelty **off**, sender_balance **off**, recipient_balance **off**.

### Missing values (top 15 columns)

| column | missing |
|---|---|
| id_24 | 99.20% |
| id_25 | 99.13% |
| id_07 | 99.13% |
| id_08 | 99.13% |
| id_21 | 99.13% |
| id_26 | 99.13% |
| id_22 | 99.12% |
| id_23 | 99.12% |
| id_27 | 99.12% |
| dist2 | 93.63% |
| D7 | 93.41% |
| id_18 | 92.36% |
| D13 | 89.51% |
| D14 | 89.47% |
| D12 | 89.04% |

### Fraud by type

| type | rows | fraud |
|---|---|---|
| C | 68,519 | 8,008 |
| H | 33,024 | 1,574 |
| R | 37,699 | 1,426 |
| S | 11,628 | 686 |
| W | 439,670 | 8,969 |

### Repeated ids

| id | distinct | rows whose id repeats | most rows for one id |
|---|---|---|---|
| sender_id | 217,850 | 78.80% | 1,414 |


## 02 Split protocol

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 02 (src/fraud/stages/s02_splits.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

### Periods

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

### Hyperparameter folds

| fold | train on | validate on |
|---|---|---|
| 1 | days 1–91 | days 92–121 |
| 2 | days 1–106 | days 107–121 |

Check days inside the calibration period: **days 145–151** (calibration and thresholds fitted on the period's earlier days are measured on it, out of sample).

### Final-test rule (fixed now, before any model is trained)

> The proposed model replaces the best hand-written rule only if, on the test period, its total cost at the thresholds approved in stage 06 is significantly lower than the rule's (paired bootstrap over transactions, 95%). PR-AUC is reported with its interval but does not decide.

Protocol status: **frozen now** (`results/ieee_cis/splits.json`).


## 03 Features

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 03 (src/fraud/stages/s03_features.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Builder: generic (fraud.generic_features). **104 model inputs.**

Feature groups on: time_of_day, type_one_hot, sender_history. Switched off (the data lacks the columns they need): recipient_history, pair_novelty, sender_balance, recipient_balance.

### Inputs

| feature | group | meaning | missing | PR-AUC alone (train) | flagged |
|---|---|---|---|---|---|
| amount | amount | amount | 0.00% | 0.0435 | no |
| log_amount | amount | amount | 0.00% | 0.0435 | no |
| hour_sin | time_of_day | time of day | 0.00% | 0.0416 | no |
| hour_cos | time_of_day | time of day | 0.00% | 0.0342 | no |
| weekday_sin | time_of_day | time of day | 0.00% | 0.0353 | no |
| weekday_cos | time_of_day | time of day | 0.00% | 0.0353 | no |
| type_W | type | type | 0.00% | 0.0523 | no |
| type_C | type | type | 0.00% | 0.0612 | no |
| type_R | type | type | 0.00% | 0.0342 | no |
| type_H | type | type | 0.00% | 0.0347 | no |
| type_S | type | type | 0.00% | 0.0347 | no |
| sender_n_before | sender_history | sender history | 0.00% | 0.0476 | no |
| sender_n_1h | sender_history | sender history | 0.00% | 0.0456 | no |
| sender_amount_sum_1h | sender_history | sender history | 0.00% | 0.0440 | no |
| sender_n_24h | sender_history | sender history | 0.00% | 0.0496 | no |
| sender_amount_sum_24h | sender_history | sender history | 0.00% | 0.0472 | no |
| sender_n_168h | sender_history | sender history | 0.00% | 0.0560 | no |
| sender_amount_sum_168h | sender_history | sender history | 0.00% | 0.0551 | no |
| sender_n_720h | sender_history | sender history | 0.00% | 0.0519 | no |
| sender_amount_sum_720h | sender_history | sender history | 0.00% | 0.0508 | no |
| sender_avg_amount_before | sender_history | sender history | 0.00% | 0.0383 | no |
| sender_amount_vs_avg | sender_history | sender history | 0.00% | 0.0349 | no |
| sender_hours_since_previous | sender_history | sender history | 0.00% | 0.0321 | no |
| is_sender_first | sender_history | sender history | 0.00% | 0.0385 | no |
| shared_DeviceInfo_senders_before | shared_entities | shared entities | 75.61% | 0.0508 | no |
| shared_P_emaildomain_senders_before | shared_entities | shared entities | 15.81% | 0.0413 | no |
| shared_addr1_senders_before | shared_entities | shared entities | 11.16% | 0.0686 | no |
| card1 | passthrough | passthrough | 0.00% | 0.0365 | no |
| card2 | passthrough | passthrough | 1.80% | 0.0355 | no |
| card3 | passthrough | passthrough | 0.26% | 0.0618 | no |
| card5 | passthrough | passthrough | 0.79% | 0.0431 | no |
| addr1 | passthrough | passthrough | 11.16% | 0.0683 | no |
| addr2 | passthrough | passthrough | 11.16% | 0.0613 | no |
| dist1 | passthrough | passthrough | 61.87% | 0.0417 | no |
| dist2 | passthrough | passthrough | 91.99% | 0.0451 | no |
| D1 | passthrough | passthrough | 0.00% | 0.0400 | no |
| D2 | passthrough | passthrough | 50.78% | 0.0424 | no |
| D3 | passthrough | passthrough | 48.36% | 0.0407 | no |
| D4 | passthrough | passthrough | 32.38% | 0.0354 | no |
| D5 | passthrough | passthrough | 55.85% | 0.0352 | no |
| D6 | passthrough | passthrough | 87.12% | 0.0551 | no |
| D7 | passthrough | passthrough | 93.52% | 0.0569 | no |
| D8 | passthrough | passthrough | 85.29% | 0.0443 | no |
| D9 | passthrough | passthrough | 85.29% | 0.0538 | no |
| D10 | passthrough | passthrough | 17.39% | 0.0432 | no |
| D11 | passthrough | passthrough | 61.66% | 0.0420 | no |
| D12 | passthrough | passthrough | 88.54% | 0.0622 | no |
| D13 | passthrough | passthrough | 89.69% | 0.0540 | no |
| D14 | passthrough | passthrough | 89.22% | 0.0617 | no |
| D15 | passthrough | passthrough | 18.80% | 0.0420 | no |
| id_01 | passthrough | passthrough | 71.13% | 0.0441 | no |
| id_02 | passthrough | passthrough | 71.80% | 0.0612 | no |
| id_03 | passthrough | passthrough | 87.14% | 0.0571 | no |
| id_04 | passthrough | passthrough | 87.14% | 0.0534 | no |
| id_05 | passthrough | passthrough | 72.56% | 0.0534 | no |
| id_06 | passthrough | passthrough | 72.56% | 0.0474 | no |
| id_07 | passthrough | passthrough | 98.95% | 0.0350 | no |
| id_08 | passthrough | passthrough | 98.95% | 0.0348 | no |
| id_09 | passthrough | passthrough | 85.29% | 0.0577 | no |
| id_10 | passthrough | passthrough | 85.29% | 0.0550 | no |
| id_11 | passthrough | passthrough | 71.76% | 0.0523 | no |
| id_13 | passthrough | passthrough | 75.29% | 0.0499 | no |
| id_14 | passthrough | passthrough | 82.10% | 0.0361 | no |
| id_17 | passthrough | passthrough | 72.03% | 0.0705 | no |
| id_18 | passthrough | passthrough | 91.03% | 0.0445 | no |
| id_19 | passthrough | passthrough | 72.04% | 0.0483 | no |
| id_20 | passthrough | passthrough | 72.04% | 0.0580 | no |
| id_21 | passthrough | passthrough | 98.95% | 0.0356 | no |
| id_22 | passthrough | passthrough | 98.95% | 0.0354 | no |
| id_24 | passthrough | passthrough | 99.03% | 0.0348 | no |
| id_25 | passthrough | passthrough | 98.95% | 0.0352 | no |
| id_26 | passthrough | passthrough | 98.95% | 0.0357 | no |
| id_32 | passthrough | passthrough | 82.57% | 0.0368 | no |
| cat_ProductCD | categorical | categorical | 0.00% | 0.0478 | no |
| cat_card4 | categorical | categorical | 0.00% | 0.0354 | no |
| cat_card6 | categorical | categorical | 0.00% | 0.0486 | no |
| cat_P_emaildomain | categorical | categorical | 0.00% | 0.0357 | no |
| cat_R_emaildomain | categorical | categorical | 0.00% | 0.0486 | no |
| cat_M1 | categorical | categorical | 0.00% | 0.0414 | no |
| cat_M2 | categorical | categorical | 0.00% | 0.0413 | no |
| cat_M3 | categorical | categorical | 0.00% | 0.0414 | no |
| cat_M4 | categorical | categorical | 0.00% | 0.0500 | no |
| cat_M5 | categorical | categorical | 0.00% | 0.0350 | no |
| cat_M6 | categorical | categorical | 0.00% | 0.0517 | no |
| cat_M7 | categorical | categorical | 0.00% | 0.0387 | no |
| cat_M8 | categorical | categorical | 0.00% | 0.0388 | no |
| cat_M9 | categorical | categorical | 0.00% | 0.0386 | no |
| cat_id_12 | categorical | categorical | 0.00% | 0.0512 | no |
| cat_id_15 | categorical | categorical | 0.00% | 0.0494 | no |
| cat_id_16 | categorical | categorical | 0.00% | 0.0590 | no |
| cat_id_23 | categorical | categorical | 0.00% | 0.0350 | no |
| cat_id_27 | categorical | categorical | 0.00% | 0.0350 | no |
| cat_id_28 | categorical | categorical | 0.00% | 0.0483 | no |
| cat_id_29 | categorical | categorical | 0.00% | 0.0481 | no |
| cat_id_30 | categorical | categorical | 0.00% | 0.0372 | no |
| cat_id_31 | categorical | categorical | 0.00% | 0.0658 | no |
| cat_id_33 | categorical | categorical | 0.00% | 0.0369 | no |
| cat_id_34 | categorical | categorical | 0.00% | 0.0363 | no |
| cat_id_35 | categorical | categorical | 0.00% | 0.0680 | no |
| cat_id_36 | categorical | categorical | 0.00% | 0.0517 | no |
| cat_id_37 | categorical | categorical | 0.00% | 0.0507 | no |
| cat_id_38 | categorical | categorical | 0.00% | 0.0551 | no |
| cat_DeviceType | categorical | categorical | 0.00% | 0.0587 | no |
| cat_DeviceInfo | categorical | categorical | 0.00% | 0.0542 | no |

### Leakage checks

1. **Prefix rebuild** on the first 200,000 rows: model inputs that changed: **none**.

2. **Batch vs online**: no online scoring path for this dataset yet (not checked).

3. **Single-input scan** (PR-AUC above 0.95): none flagged.


## 04 Baselines

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 04 (src/fraud/stages/s04_baselines.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Rules are designed on days 1–121 only. BLOCK when more than 80% of a rule's hits on the design days are fraud, otherwise REVIEW.

### Rules

- **card_burst** (REVIEW): three or more earlier transactions on the same card proxy in the last hour
- **large_amount** (REVIEW): an amount at or above the cut-off
- **rule_engine** (highest of the two): each transaction gets the highest tier either rule gives

Cut-off found on the design days: **31.42** (73 candidates).

| rule | tier | period | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|---|
| card_burst | REVIEW | design | 2,082,043.26 | 13,740 | 6.66% | 2.73% | 0.00% |
| card_burst | REVIEW | calibrate | 441,432.15 | 2,741 | 3.08% | 1.45% | 0.00% |
| large_amount | REVIEW | design | 413,827.68 | 3,191 | 78.32% | 83.97% | 0.00% |
| large_amount | REVIEW | calibrate | 81,619.40 | 552 | 80.48% | 84.21% | 0.00% |
| rule_engine | highest of the two | design | 410,686.45 | 2,838 | 80.72% | 84.87% | 0.00% |
| rule_engine | highest of the two | calibrate | 81,326.75 | 524 | 81.47% | 84.65% | 0.00% |

Best rule on the design days: **rule_engine**. It is scored on the test period in stage 07.

### Trivial policies (calibration period)

| policy | period | cost | fraud let through | review rate | block rate |
|---|---|---|---|---|---|
| allow_everything | calibrate | 450,144.88 | 2,828 | 0.00% | 0.00% |
| review_everything | calibrate | 83,655.00 | 0 | 100.00% | 0.00% |
| block_everything | calibrate | 404,135.00 | 0 | 0.00% | 100.00% |


## 05 Models

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 05 (src/fraud/stages/s05_models.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Every model is compared on the calibration period, 30 days (122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151). Hyperparameters were chosen on folds inside train + tune. "Better" and "worse" need a paired bootstrap win that survives a Holm correction across all models; anything else is "comparable".

| model | PR-AUC [95% CI] | check-day cost | vs lightgbm | vs logreg |
|---|---|---|---|---|
| LightGBM | 0.4258 [0.4085, 0.4463] | 16,615.94 | reference | significantly better |
| Logistic regression | 0.2480 [0.2315, 0.2652] | 15,781.12 | significantly worse | reference |

Check-day cost: calibration and thresholds fitted on the period's other days, cost measured on days 145–151 (out of sample).

**Proposed model: lightgbm** (reference: lightgbm).


## 06 Decisions

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 06 (src/fraud/stages/s06_decisions.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Model: **lightgbm**. Calibration: **platt**. Threshold rule: lowest worst-case cost when the calibrated odds are scaled anywhere from 1/2x to 2x.

| operating point | review ≥ | block ≥ | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| safe (deployed rule) | 0.00625635 | 0.78 | 71,108.01 | 108 | 67.55% | 17 |
| cheapest (no margin) | 0.00952085 | 0.78 | 70,977.58 | 197 | 52.18% | 17 |
| block_nothing | 2 | 2 | 450,144.88 | 2,828 | 0.00% | 0 |
| review_everything | 0 | 2 | 83,655.00 | 0 | 100.00% | 0 |

These costs are in sample: the thresholds were chosen on the same days.

### Distance to the cost cliff

The lowest-scoring fraud that is still caught has probability 0.00626325. Every score could shrink by **×1.00** (in odds) before it slipped under the review threshold; just past that point the cost is 71,202.96 instead of 71,108.01.

### Out of sample: fitted on the other days, cost on days 145–151

| model | calibration | cost | fraud let through | legit reviewed | wrongful blocks | frauds given 0 |
|---|---|---|---|---|---|---|
| proposed | isotonic | 17,738.04 | 16 | 79.09% | 1 | 1 |
| proposed | platt | 16,615.94 | 21 | 71.10% | 3 | 0 |


## 07 Final test

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 07 (src/fraud/stages/s07_final_test.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Test period: 89,326 rows, 3,114 fraud.

### The rule (written before the test)

> The proposed model replaces the best hand-written rule only if, on the test period, its total cost at the thresholds approved in stage 06 is significantly lower than the rule's (paired bootstrap over transactions, 95%). PR-AUC is reported with its interval but does not decide.

### Result

|  | PR-AUC [95% CI] | ROC-AUC [95% CI] | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| lightgbm (challenger) | 0.3702 [0.3547, 0.3869] | 0.8485 [0.8420, 0.8555] | 74,540.54 | 137 | 69.48% | 28 |
| rule_engine (incumbent) | 0.0326 [0.0314, 0.0339] | 0.4625 [0.4562, 0.4698] | 88,832.49 | 692 | 85.28% | 0 |

- PR-AUC difference: 0.3376 [0.3218, 0.3547]
- Cost difference: -14,291.95 [-17,217.93, -11,294.16]

Conditions: cost_significantly_lower **met**.

**lightgbm meets the rule: it replaces rule_engine.**

### Rules on the test period

| rule | tier | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|
| card_burst | REVIEW | 471,171.77 | 2,991 | 3.95% | 3.43% | 0.00% |
| large_amount | REVIEW | 89,101.34 | 747 | 76.01% | 84.38% | 0.00% |
| rule_engine | highest of the two | 88,832.49 | 692 | 77.78% | 85.02% | 0.00% |
| lightgbm | model | 74,540.54 | 137 | 95.60% | 70.14% | 0.28% |

For scale: blocking nothing would cost 477,355.93; reviewing everything 89,326.00.

### Other review costs

The same thresholds and transactions, with a review priced differently. The verdict above uses the configured review cost; these rows do not change it.

| review cost | model cost | rule cost | model minus rule [95% CI] |
|---|---|---|---|
| 1.00 | 74,540.54 | 88,832.49 | -14,291.95 [-17,217.93, -11,294.16] |
| 5.00 | 325,140.54 | 392,604.49 | -67,463.95 [-70,845.29, -64,038.88] |
| 10.00 | 638,390.54 | 772,319.49 | -133,928.95 [-138,502.19, -129,172.19] |


## 08 Robustness

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 08 (src/fraud/stages/s08_robustness.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

### Drift against the training period

| period | status | score PSI | largest input PSI | review rate | block rate |
|---|---|---|---|---|---|
| tune | alert | 0.1022 | shared_P_emaildomain_senders_before 0.789, id_13 0.550, shared_addr1_senders_before 0.526 | 69.14% | 0.50% |
| calibrate | alert | 0.0762 | shared_P_emaildomain_senders_before 2.926, shared_addr1_senders_before 0.909, cat_M8 0.504 | 68.18% | 0.35% |
| test | alert | 0.1254 | shared_P_emaildomain_senders_before 2.891, shared_addr1_senders_before 1.031, cat_M8 0.555 | 70.14% | 0.28% |

PSI above 0.25 raises an alert, from 0.1 a warning. Rates alert outside 0.5x to 2x the rate observed on the calibration period.

### Stress test

Shifted: amount, on test (days 152–182).

| shift | by | PR-AUC | cost | fraud let through | PSI alert |
|---|---|---|---|---|---|
| none |  | 0.3702 | 74,540.54 | 137 | – |
| multiply | 0.5000 | 0.3734 | 73,183.64 | 160 | yes |
| multiply | 2.0000 | 0.3452 | 78,739.45 | 119 | yes |

### Ablation (calibration period)

Full lightgbm: PR-AUC 0.4121.

| without | inputs removed | PR-AUC | difference | significant |
|---|---|---|---|---|
| amount | 2 | 0.3885 | -0.0236 | yes |
| categorical | 31 | 0.3746 | -0.0375 | yes |
| passthrough | 46 | 0.1855 | -0.2266 | yes |
| sender_history | 13 | 0.3958 | -0.0163 | yes |
| shared_entities | 3 | 0.4273 | +0.0152 | yes |
| time_of_day | 4 | 0.4043 | -0.0078 | yes |
| type | 5 | 0.4039 | -0.0082 | yes |

### Label delay

| labels late by (days) | trained on | PR-AUC | difference | significant |
|---|---|---|---|---|
| 0 | days 1–91 | 0.4121 | +0.0000 | no |
| 7 | days 1–84 | 0.3784 | -0.0337 | yes |
| 14 | days 1–77 | 0.3760 | -0.0361 | yes |
| 30 | days 1–61 | 0.3397 | -0.0724 | yes |


## 09 Explanations

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 09 (src/fraud/stages/s09_explain.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

### What the model relies on (days 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151)

Mean |SHAP| in log-odds over 2,828 frauds and a sample of 20,000 legitimate transactions.

| input | fraud rows | legitimate rows |
|---|---|---|
| cat_card6 | 0.7817 | 0.4349 |
| shared_P_emaildomain_senders_before | 0.7419 | 0.4412 |
| D2 | 0.6930 | 0.5594 |
| amount | 0.6487 | 0.4730 |
| shared_addr1_senders_before | 0.5638 | 0.3858 |
| cat_M4 | 0.5351 | 0.4939 |
| card1 | 0.5019 | 0.4314 |
| dist1 | 0.4864 | 0.4095 |
| card2 | 0.4857 | 0.4121 |
| addr1 | 0.4696 | 0.3454 |
| D8 | 0.4133 | 0.1273 |
| card3 | 0.3842 | 0.1096 |
| D15 | 0.3811 | 0.3199 |
| D3 | 0.3449 | 0.2027 |
| time_of_day | 0.3313 | 0.2595 |

### Where it catches fraud, and where it fails (test period)

By type:

| group | rows | fraud | caught | fraud let through | review rate | block rate | wrongful blocks |
|---|---|---|---|---|---|---|---|
| W | 70,080 | 1,300 | 91.77% | 107 | 66.05% | 0.00% | 1 |
| C | 9,478 | 1,291 | 99.23% | 10 | 85.35% | 2.17% | 25 |
| R | 4,201 | 213 | 100.00% | 0 | 80.36% | 0.81% | 0 |
| S | 2,989 | 145 | 87.59% | 18 | 88.19% | 0.10% | 0 |
| H | 2,578 | 165 | 98.79% | 2 | 87.70% | 0.31% | 2 |

By amount quartile (quartiles of all test amounts):

| group | rows | fraud | caught | fraud let through | review rate | block rate | wrongful blocks |
|---|---|---|---|---|---|---|---|
| Q1 | 22,333 | 1,066 | 95.97% | 43 | 63.91% | 0.52% | 12 |
| Q2 | 22,370 | 529 | 93.01% | 37 | 62.87% | 0.11% | 2 |
| Q3 | 22,466 | 621 | 93.24% | 42 | 73.84% | 0.16% | 8 |
| Q4 | 22,157 | 898 | 98.33% | 15 | 79.99% | 0.34% | 6 |

By card:

| group | rows | fraud | caught | fraud let through | review rate | block rate | wrongful blocks |
|---|---|---|---|---|---|---|---|
| seen before the test period | 40,361 | 773 | 91.20% | 68 | 62.30% | 0.10% | 1 |
| new in the test period | 48,965 | 2,341 | 97.05% | 69 | 76.60% | 0.43% | 27 |

The frauds it scored lowest:

| group | amount | probability | tier |
|---|---|---|---|
| S | 15.00 | 0.000447045 | ALLOW |
| W | 57.95 | 0.000448712 | ALLOW |
| W | 107.95 | 0.000480347 | ALLOW |
| W | 57.95 | 0.000552685 | ALLOW |
| S | 25.00 | 0.000559284 | ALLOW |
| S | 20.00 | 0.000591514 | ALLOW |
| S | 15.00 | 0.000591583 | ALLOW |
| S | 10.00 | 0.000594952 | ALLOW |
| S | 10.00 | 0.000637583 | ALLOW |
| S | 25.00 | 0.000660026 | ALLOW |


## 10 Packaging

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 10 (src/fraud/stages/s10_package.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

The model card is in [MODEL_CARD.md](MODEL_CARD.md).

Registered: **yes** at `models/registry/fraud_scorer/ieee_cis/v1`.

