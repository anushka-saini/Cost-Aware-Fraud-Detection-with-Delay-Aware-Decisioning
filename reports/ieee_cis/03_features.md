# 03 Features

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 03 (src/fraud/stages/s03_features.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Builder: generic (fraud.generic_features). **104 model inputs.**

Feature groups on: time_of_day, type_one_hot, sender_history. Switched off (the data lacks the columns they need): recipient_history, pair_novelty, sender_balance, recipient_balance.

## Inputs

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

## Leakage checks

1. **Prefix rebuild** on the first 200,000 rows: model inputs that changed: **none**.

2. **Batch vs online**: no online scoring path for this dataset yet (not checked).

3. **Single-input scan** (PR-AUC above 0.95): none flagged.
