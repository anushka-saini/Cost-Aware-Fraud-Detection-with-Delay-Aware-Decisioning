# 07 Final test

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 07 (src/fraud/stages/s07_final_test.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Test period: 89,326 rows, 3,114 fraud.

## The rule (written before the test)

> The proposed model replaces the best hand-written rule only if, on the test period, its total cost at the thresholds approved in stage 06 is significantly lower than the rule's (paired bootstrap over transactions, 95%). PR-AUC is reported with its interval but does not decide.

## Result

|  | PR-AUC [95% CI] | ROC-AUC [95% CI] | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| lightgbm (challenger) | 0.3702 [0.3547, 0.3869] | 0.8485 [0.8420, 0.8555] | 74,540.54 | 137 | 69.48% | 28 |
| rule_engine (incumbent) | 0.0326 [0.0314, 0.0339] | 0.4625 [0.4562, 0.4698] | 88,832.49 | 692 | 85.28% | 0 |

- PR-AUC difference: 0.3376 [0.3218, 0.3547]
- Cost difference: -14,291.95 [-17,217.93, -11,294.16]

Conditions: cost_significantly_lower **met**.

**lightgbm meets the rule: it replaces rule_engine.**

## Rules on the test period

| rule | tier | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|
| card_burst | REVIEW | 471,171.77 | 2,991 | 3.95% | 3.43% | 0.00% |
| large_amount | REVIEW | 89,101.34 | 747 | 76.01% | 84.38% | 0.00% |
| rule_engine | highest of the two | 88,832.49 | 692 | 77.78% | 85.02% | 0.00% |
| lightgbm | model | 74,540.54 | 137 | 95.60% | 70.14% | 0.28% |

For scale: blocking nothing would cost 477,355.93; reviewing everything 89,326.00.

## Other review costs

The same thresholds and transactions, with a review priced differently. The verdict above uses the configured review cost; these rows do not change it.

| review cost | model cost | rule cost | model minus rule [95% CI] |
|---|---|---|---|
| 1.00 | 74,540.54 | 88,832.49 | -14,291.95 [-17,217.93, -11,294.16] |
| 5.00 | 325,140.54 | 392,604.49 | -67,463.95 [-70,845.29, -64,038.88] |
| 10.00 | 638,390.54 | 772,319.49 | -133,928.95 [-138,502.19, -129,172.19] |
