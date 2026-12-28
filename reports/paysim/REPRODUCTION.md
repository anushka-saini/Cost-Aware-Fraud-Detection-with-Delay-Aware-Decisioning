# Reproduction of model v3 on PaySim mobile-money simulator

Written by `fraud reproduce --dataset paysim`. Overall: **PASS**.

Every stage ran in frozen mode: model v3's saved models were loaded (nothing retuned; the only refits are the deterministic LightGBM checks) and every recorded model v3 number was recomputed by the new stage code and compared with `results/metrics.json`. Numbers must agree to within 1e-6, counts and decisions exactly. Collected with `--collect`: each stage's comparison is the one it recorded when it last ran, and every stage was checked to have run on the current code and config.

| recorded section | stage | numbers compared | bit-identical | largest difference | decision values | mismatches | missing | result |
|---|---|---|---|---|---|---|---|---|
| feature_verification | 03 | 41 | 41 | 0 | 1 | 0 | 0 | PASS |
| model_comparison | 05 | 901 | 853 | 1.11e-15 | 174 | 0 | 0 | PASS |
| model_tuning | 05 | 200 | 189 | 1.11e-16 | 2 | 0 | 0 | PASS |
| model_comparison_ladder | 05 | 45 | 45 | 0 | 30 | 0 | 0 | PASS |
| calibration_and_thresholds | 06 | 261 | 261 | 0 | 26 | 0 | 0 | PASS |
| final_test | 07 | 91 | 91 | 0 | 10 | 0 | 0 | PASS |
| rule_baselines | 07 | 171 | 171 | 0 | 10 | 0 | 0 | PASS |
| monitoring | 08 | 185 | 185 | 0 | 212 | 0 | 0 | PASS |
| explainability | 09 | 66 | 66 | 0 | 17 | 0 | 0 | PASS |
| breakdown_by_type_and_amount | 09 | 81 | 81 | 0 | 17 | 0 | 0 | PASS |
| **all** | | **2,042** | **1,983** | **1.11e-15** | **499** | **0** | **0** | **PASS** |

## Other checks

- PASS audit_checks: n_rows_matches_feature_verification = True, configured_window_is_usable_window = True
- PASS split_checks: test_rows_match_final_test = True, calibrate_rows_match_rule_baselines = True, design_rows_match_rule_baselines = True
- PASS saved_model_scores: max_abs_difference_by_family = {'logreg': {'max_abs_difference_vs_saved_scores': 0.0}, 'random_forest': {'max_abs_difference_vs_saved_scores': 3.3306690738754696e-16}, 'lightgbm': {'max_abs_difference_vs_saved_scores': 0.0}, 'catboost': {'max_abs_difference_vs_saved_scores': 0.0}, 'xgboost': {'max_abs_difference_vs_saved_scores': 0.0}, 'mlp': {'max_abs_difference_vs_saved_scores': 0.0}, 'resnet': {'max_abs_difference_vs_saved_scores': 2.9802322387695312e-08}, 'ft_transformer': {'max_abs_difference_vs_saved_scores': 2.9802322387695312e-08}, 'tabm': {'max_abs_difference_vs_saved_scores': 1.4901161193847656e-08}}
- PASS saved_ensembles: max_abs_difference = {'v2_deployed': 0.0, 'lightgbm_v2_settings': 0.0, 'logreg': 0.0, 'random_forest': 3.3306690738754696e-16, 'lightgbm': 0.0, 'catboost': 0.0, 'xgboost': 0.0, 'mlp': 0.0, 'resnet': 3.5390257842327077e-09, 'ft_transformer': 7.450580596923828e-09, 'tabm': 2.980232227667301e-09, 'autoencoder': 0.0, 'stacked': 1.3877787807814457e-15}
- PASS lightgbm_refit: what = model v3's tuned LightGBM retrained from its saved settings on days 5-7, all 5 seeds, scored on days 11-13, max_abs_difference_vs_saved_scores = 0.0, pr_auc_refit_ensemble = 0.8820381836607003, pr_auc_saved_ensemble = 0.8820381836607003
- PASS final_calibrator_and_thresholds: method_same = True, thresholds_same = True, max_abs_difference_on_200_scores = 0.0
- PASS registered_bundle: bundle = fraud_scorer v3, n_models = 5, n_seeds_in_run = 5, max_score_difference_on_calibration_rows = 0.0, calibrator_max_difference = 0.0, thresholds_same = True, features_same = True, stored_metrics_match_record = True
