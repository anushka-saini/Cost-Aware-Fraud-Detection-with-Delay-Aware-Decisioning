# 05 Models

*Dataset: IEEE-CIS Fraud Detection (Vesta) (`ieee_cis`). Written by `fraud run --dataset ieee_cis --stage 05 (src/fraud/stages/s05_models.py)`. Every number here is in `results/ieee_cis/metrics.json`, unrounded.*

Every model is compared on the calibration period, 30 days (122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151). Hyperparameters were chosen on folds inside train + tune. "Better" and "worse" need a paired bootstrap win that survives a Holm correction across all models; anything else is "comparable".

| model | PR-AUC [95% CI] | check-day cost | vs lightgbm | vs logreg |
|---|---|---|---|---|
| LightGBM | 0.4258 [0.4085, 0.4463] | 16,615.94 | reference | significantly better |
| Logistic regression | 0.2480 [0.2315, 0.2652] | 15,781.12 | significantly worse | reference |

Check-day cost: calibration and thresholds fitted on the period's other days, cost measured on days 145–151 (out of sample).

**Proposed model: lightgbm** (reference: lightgbm).
