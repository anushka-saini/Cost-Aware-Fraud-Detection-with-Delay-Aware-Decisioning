# 08 Robustness

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 08 (src/fraud/stages/s08_robustness.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

## Drift against the training period

| period | status | score PSI | largest input PSI | review rate | block rate |
|---|---|---|---|---|---|
| tune | alert | 0.1022 | shared_P_emaildomain_senders_before 0.789, id_13 0.550, shared_addr1_senders_before 0.526 | 69.14% | 0.50% |
| calibrate | alert | 0.0762 | shared_P_emaildomain_senders_before 2.926, shared_addr1_senders_before 0.909, cat_M8 0.504 | 68.18% | 0.35% |
| test | alert | 0.1254 | shared_P_emaildomain_senders_before 2.891, shared_addr1_senders_before 1.031, cat_M8 0.555 | 70.14% | 0.28% |

PSI above 0.25 raises an alert, from 0.1 a warning. Rates alert outside 0.5x to 2x the rate observed on the calibration period.

## Stress test

Shifted: amount, on test (days 152–182).

| shift | by | PR-AUC | cost | fraud let through | PSI alert |
|---|---|---|---|---|---|
| none |  | 0.3702 | 74,540.54 | 137 | – |
| multiply | 0.5000 | 0.3734 | 73,183.64 | 160 | yes |
| multiply | 2.0000 | 0.3452 | 78,739.45 | 119 | yes |

## Ablation (calibration period)

Full lightgbm: PR-AUC 0.4121.

| without | inputs removed | PR-AUC | difference | significant |
|---|---|---|---|---|
| amount | 2 | 0.3885 | -0.0236 | yes |
| categorical | 31 | 0.3746 | -0.0375 | yes |
| passthrough | 46 | 0.1855 | -0.2266 | yes |
| sender_history | 13 | 0.3958 | -0.0163 | yes |
| shared_entities | 3 | 0.4273 | +0.0152 | yes |
| time_of_day | 4 | 0.4043 | -0.0078 | yes |
| type | 5 | 0.4039 | -0.0082 | yes |

## Label delay

| labels late by (days) | trained on | PR-AUC | difference | significant |
|---|---|---|---|---|
| 0 | days 1–91 | 0.4121 | +0.0000 | no |
| 7 | days 1–84 | 0.3784 | -0.0337 | yes |
| 14 | days 1–77 | 0.3760 | -0.0361 | yes |
| 30 | days 1–61 | 0.3397 | -0.0724 | yes |
