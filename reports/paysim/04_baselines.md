# 04 Baselines

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 04 (src/fraud/stages/s04_baselines.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Rules are designed on days 5–10 only. BLOCK when more than 80% of a rule's hits on the design days are fraud, otherwise REVIEW.

## Rules

- **paysim_flag** (BLOCK): the simulator's built-in flag
- **empties_account** (BLOCK): a TRANSFER or CASH_OUT whose amount equals the sender's whole balance (to the cent, balance above 0)
- **large_amount** (REVIEW): a TRANSFER or CASH_OUT of at least the cut-off amount
- **rule_engine** (highest of the three): the flag and the whole-balance rule with their tier, then the large-amount rule; each transaction gets the highest tier any rule gives

Cut-off found on the design days: **228,093.63** (100 candidates).

| rule | tier | period | cost | fraud let through | recall | review rate | block rate |
|---|---|---|---|---|---|---|---|
| paysim_flag | BLOCK | design | 2,292,809,670.92 | 1,575 | 0.13% | 0.00% | 0.00% |
| paysim_flag | BLOCK | calibrate | 1,125,468,844.32 | 785 | 0.13% | 0.00% | 0.00% |
| empties_account | BLOCK | design | 210,989,142.78 | 28 | 98.22% | 0.00% | 0.06% |
| empties_account | BLOCK | calibrate | 120,000,000.00 | 13 | 98.35% | 0.00% | 0.07% |
| large_amount | REVIEW | design | 52,882,521.19 | 550 | 65.12% | 16.24% | 0.00% |
| large_amount | REVIEW | calibrate | 27,056,713.36 | 285 | 63.74% | 16.05% | 0.00% |
| rule_engine | highest of the three | design | 546,382.83 | 4 | 99.75% | 16.20% | 0.06% |
| rule_engine | highest of the three | calibrate | 188,330.00 | 1 | 99.87% | 16.01% | 0.07% |

Best rule on the design days: **rule_engine**. It is scored on the test period in stage 07.

## Trivial policies (calibration period)

| policy | period | cost | fraud let through | review rate | block rate |
|---|---|---|---|---|---|
| allow_everything | calibrate | 1,126,005,468.73 | 786 | 0.00% | 0.00% |
| review_everything | calibrate | 1,176,235.00 | 0 | 100.00% | 0.00% |
| block_everything | calibrate | 5,877,245.00 | 0 | 0.00% | 100.00% |
