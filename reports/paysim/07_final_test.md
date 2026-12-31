# 07 Final test

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 07 (src/fraud/stages/s07_final_test.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Test period: 1,202,642 rows, 822 fraud.

*PaySim: this is model v3's one-time held-out test (run once, 6 Nov 2026), rebuilt from the saved models to check the pipeline reproduces it. It was not run again as a test and nothing was chosen from it.*

## The rule (written before the test)

> V3 replaces V2 only if its days 14-16 PR-AUC is significantly higher (paired bootstrap, 95%) AND its cost at the approved thresholds is not significantly higher than V2's at its deployed thresholds. Otherwise V2 stays deployed.

## Result

|  | PR-AUC [95% CI] | ROC-AUC [95% CI] | cost | fraud let through | legit reviewed | wrongful blocks |
|---|---|---|---|---|---|---|
| lightgbm (challenger) | 0.8730 [0.8474, 0.8927] | 0.9990 [0.9987, 0.9992] | 32,586.00 | 0 | 2.69% | 3 |
| v2_deployed (incumbent) | 0.8632 [0.8384, 0.8835] | 0.9989 [0.9986, 0.9991] | 33,744.00 | 0 | 2.79% | 3 |

- PR-AUC difference: 0.0098 [0.0057, 0.0149]
- Cost difference: -1,158.00 [-1,286.10, -1,026.92]

Conditions: pr_auc_significantly_higher **met**, cost_not_significantly_higher **met**.

**lightgbm meets the rule: it replaces v2_deployed.**

## Rules on the test period

| rule | tier | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|
| paysim_flag | BLOCK | 1,357,626,202.58 | 821 | 0.12% | 0.00% | 0.00% |
| empties_account | BLOCK | 180,000,000.00 | 19 | 97.69% | 0.00% | 0.07% |
| large_amount | REVIEW | 28,322,059.20 | 295 | 64.11% | 16.40% | 0.00% |
| rule_engine | highest of the three | 196,675.00 | 1 | 99.88% | 16.35% | 0.07% |
| lightgbm | model | 32,586.00 | 0 | 100.00% | 2.71% | 0.05% |

For scale: blocking nothing would cost 1,362,518,395.67; reviewing everything 1,202,642.00.
