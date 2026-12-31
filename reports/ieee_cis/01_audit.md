# 01 Data audit

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 01 (src/fraud/stages/s01_audit.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

## Size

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

## Which days are usable

Rule: a day is dense when it has at least 0.5 x the median day's rows (3,049.50 rows). Longest run of dense days: **days 1–182**. The config's periods cover days 1–182. They sit inside the usable window.

![01_daily_volume](figures/01_daily_volume.png)

## Columns the adapter could fill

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

## Missing values (top 15 columns)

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

## Fraud by type

| type | rows | fraud |
|---|---|---|
| C | 68,519 | 8,008 |
| H | 33,024 | 1,574 |
| R | 37,699 | 1,426 |
| S | 11,628 | 686 |
| W | 439,670 | 8,969 |

## Repeated ids

| id | distinct | rows whose id repeats | most rows for one id |
|---|---|---|---|
| sender_id | 217,850 | 78.80% | 1,414 |
