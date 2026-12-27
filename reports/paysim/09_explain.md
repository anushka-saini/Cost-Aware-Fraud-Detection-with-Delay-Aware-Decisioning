# 09 Explanations

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 09 (src/fraud/stages/s09_explain.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

## What the model relies on (days 11, 12, 13)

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

## Where it catches fraud, and where it fails (test period)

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
