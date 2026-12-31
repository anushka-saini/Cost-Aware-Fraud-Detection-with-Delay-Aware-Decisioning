# 04 Baselines

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 04 (src/fraud/stages/s04_baselines.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Rules are designed on days 1–121 only. BLOCK when more than 80% of a rule's hits on the design days are fraud, otherwise REVIEW.

## Rules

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

## Trivial policies (calibration period)

| policy | period | cost | fraud let through | review rate | block rate |
|---|---|---|---|---|---|
| allow_everything | calibrate | 450,144.88 | 2,828 | 0.00% | 0.00% |
| review_everything | calibrate | 83,655.00 | 0 | 100.00% | 0.00% |
| block_everything | calibrate | 404,135.00 | 0 | 0.00% | 100.00% |
