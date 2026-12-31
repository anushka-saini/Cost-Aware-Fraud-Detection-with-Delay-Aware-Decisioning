# 09 Explanations

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 09 (src/fraud/stages/s09_explain.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

## What the model relies on (days 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151)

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

## Where it catches fraud, and where it fails (test period)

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
