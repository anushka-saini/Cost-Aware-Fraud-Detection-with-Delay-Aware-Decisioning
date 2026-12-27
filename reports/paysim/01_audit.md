# 01 Data audit

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 01 (src/fraud/stages/s01_audit.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

## Size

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

## Which days are usable

Rule: a day is dense when it has at least 0.5 x the median day's rows (54,890.00 rows). Longest run of dense days: **days 5–16**. The config's periods cover days 5–16 (configured window: days 5–16). They sit inside the usable window.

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
| recipient_id | yes |
| sender_balance_before | yes |
| sender_balance_after | yes |
| recipient_balance_before | yes |
| recipient_balance_after | yes |

Feature groups: time_of_day **on**, type_one_hot **on**, sender_history **on**, recipient_history **on**, pair_novelty **on**, sender_balance **on**, recipient_balance **on**.

## Fraud by type

| type | rows | fraud |
|---|---|---|
| CASH_IN | 1,399,284 | 0 |
| CASH_OUT | 2,237,500 | 4,116 |
| DEBIT | 41,432 | 0 |
| PAYMENT | 2,151,495 | 0 |
| TRANSFER | 532,909 | 4,097 |

## Repeated ids

| id | distinct | rows whose id repeats | most rows for one id |
|---|---|---|---|
| sender_id | 6,353,307 | 0.29% | 3 |
| recipient_id | 2,722,362 | 64.44% | 113 |
