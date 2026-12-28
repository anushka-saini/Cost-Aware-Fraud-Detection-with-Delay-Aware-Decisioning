# 03 Features

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 03 (src/fraud/stages/s03_features.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Builder: paysim (fraud.features). **16 model inputs.**

## Inputs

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

## Leakage checks

1. **Prefix rebuild** on the first 2,000,000 rows: model inputs that changed: **none**.

   Columns that are not model inputs but do use later rows (the check catches them): total_transactions (22,221 rows changed), total_transaction_amount (22,221 rows changed), avg_transaction_amount (22,221 rows changed).

2. **Batch vs online**: 2,000 sampled rows rebuilt through the serving path; largest difference 1.86e-09.

3. **Single-input scan** (PR-AUC above 0.95): none flagged.


The full rebuild from the raw CSV matches the cached table models v1-v3 trained on: **yes** (20 columns, 6,362,620 rows).
