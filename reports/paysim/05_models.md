# 05 Models

*Dataset: PaySim mobile-money simulator (`paysim`). Written by `fraud run --dataset paysim --stage 05 (src/fraud/stages/s05_models.py)`. Every number here is in `results/paysim/metrics.json`, unrounded.*

Every model is compared on the calibration period, 3 days (11, 12, 13). Hyperparameters were chosen on folds inside train + tune. "Better" and "worse" need a paired bootstrap win that survives a Holm correction across all models; anything else is "comparable".

| model | PR-AUC [95% CI] | check-day cost | vs lightgbm | vs v2_deployed |
|---|---|---|---|---|
| CatBoost | 0.8822 [0.8664, 0.9018] | 9,691.00 | comparable | significantly better |
| LightGBM | 0.8820 [0.8663, 0.9019] | 9,826.00 | reference | significantly better |
| XGBoost | 0.8798 [0.8644, 0.9004] | 18,380.00 | comparable | significantly better |
| Model v2 deployed (LightGBM, days 5-7) | 0.8749 [0.8588, 0.8945] | 10,264.00 | significantly worse | reference |
| LightGBM, model v2 settings, model v3 data setup | 0.8749 [0.8588, 0.8945] | 10,264.00 | significantly worse | comparable |
| MLP | 0.8529 [0.8341, 0.8764] | 32,805.00 | significantly worse | significantly worse |
| FT-Transformer | 0.8432 [0.8239, 0.8701] | 397,721.00 | significantly worse | significantly worse |
| ResNet-MLP | 0.8256 [0.8037, 0.8514] | 20,330.00 | significantly worse | significantly worse |
| Random Forest | 0.8008 [0.7771, 0.8281] | 20,448.00 | significantly worse | significantly worse |
| Logistic regression | 0.7838 [0.7598, 0.8113] | 51,458.66 | significantly worse | significantly worse |
| TabM | 0.6713 [0.6418, 0.6990] | 68,860.28 | significantly worse | significantly worse |
| Autoencoder (no labels, from model v2) | 0.0541 [0.0462, 0.0628] | 397,876.00 | significantly worse | significantly worse |
| Stacked ensemble (check day only) | 0.8728 [0.8339, 0.9076] | 11,735.00 | comparable | significantly better |

Check-day cost: calibration and thresholds fitted on the period's other days, cost measured on day 13 (out of sample).

**Proposed model: lightgbm** (reference: lightgbm).

Tuned reference against its simpler version: PR-AUC difference 0.0071 [0.0040, 0.0103].
