# scripts/

The analysis now runs as ten stages: `fraud run --dataset <name> --all` (code in
`src/fraud/stages/`, settings in `configs/<name>.yaml`). The scripts below stay
where they are because `results/metrics.json`, the frozen models v1–v3 PaySim record,
names each one as the `_source` of its numbers. Moving them would break those
links. They still run, but nothing new should be added to them.

## Historical: produced the frozen record of models v2 and v3 (do not rerun to change numbers)

| script | wrote | replaced by stage |
|---|---|---|
| `reproduce_results.py`, `record_first_results.py` | Model v1 numbers as reported, and reproduced | – |
| `evaluation_protocol.py`, `balance_feature_study.py`, `compare_results.py` | Model v2 protocol, `results/old_vs_new.md` | 05–07 |
| `autoencoder.py` | Model v2 autoencoder comparison | 05 |
| `rolling_retraining.py`, `stale_model_fallback.py` | Model v2 label-delay and fallback studies | 08 |
| `model_comparison.py` | Model v3 tuning, ladder and leaderboard | 05 |
| `calibration_and_thresholds.py` | Model v3 calibration and thresholds | 06 |
| `final_test.py` | Model v3 held-out test (run once, 6 Nov 2026) | 07 |
| `rule_baselines.py` | rule baselines (also loaded by `tests/test_rule_baselines.py`) | 04 |
| `explainability.py`, `breakdown_by_type_and_amount.py`, `pr_roc_curves.py` | Model v3 SHAP, breakdown and curves | 09 |
| `monitoring.py`, `verify_features.py` | Model v3 drift report, feature check | 08, 03 |
| `register_model.py`, `register_final_model.py`, `register_novelty_detector.py` | registry bundles v1–v3 | 10 |

`fraud reproduce --dataset paysim` recomputes every number these scripts
recorded, using the stage code, and checks them to within 1e-6
(`reports/paysim/REPRODUCTION.md`).

## Still current (service and demo tooling)

| script | use |
|---|---|
| `retrain.py` | scheduled retraining for the API |
| `benchmark_api.py`, `smoke_test.py` | API latency and smoke test |
| `start_api.sh` | starts the API in its container: migrations, the one-time setup, then the workers |
| `make_demo_sample.py`, `build_demo_data.py`, `build_simulator_data.py` | demo data: `data/demo/demo_sample.csv` for the Streamlit demo, `api/data/` for the replay, `results/simulator/` for the threshold simulator |
| `record_deployment.py` | records a deployment in the metrics file |
| `record_test_day_curves.py` | the dashboard's Results page: PR and ROC curve points on each model's test days (`test_day_curves` in `results/paysim/metrics.json`, `model_v2_test_day_curves` in `results/ieee_cis/metrics.json`) and IEEE-CIS v2's decisions by day. It only redraws recorded results: its PR-AUCs must equal the final tests' |

## IEEE-CIS checks outside the stages

Both read the stages' saved runs and write one section of `results/ieee_cis/metrics.json`.

| script | wrote |
|---|---|
| `compare_ieee_cis_inputs.py` | `tune_input_comparisons`: the two card IDs, and what the C and V columns would add, compared on the tune days before the test days were used |
| `ieee_cis_sensitivity_checks.py` | `test_day_sensitivity`, after the one-time final test: thresholds chosen again on the calibration days for review costs 1, 5 and 10 and scored on the test days, and logistic regression's PR-AUC and ROC-AUC on the test days. None of it changes the final test's verdict |

## IEEE-CIS model v2

Run in this order; each reads what the one before wrote and records one section of `results/ieee_cis/metrics.json`. The protocol is `model_v2` in `configs/ieee_cis.yaml`.

| script | wrote |
|---|---|
| `build_ieee_cis_card_features.py` | `model_v2_features`: the new feature groups, built from earlier rows only and checked on a prefix of the data |
| `ieee_cis_feature_ablation.py` | `model_v2_feature_ablation`: each group added in turn, kept only if validation PR-AUC rises significantly |
| `ieee_cis_tune_boosters.py` | `model_v2_tuning`: LightGBM, XGBoost and CatBoost tuned on the monthly folds, logistic regression, the blend |
| `ieee_cis_fit_final_models.py` | `model_v2_models`: the final models on days 1-121, scored on the calibration days against v1 |
| `ieee_cis_capped_decisions.py` | `model_v2_decisions`: calibration, and thresholds under v2's costs for each review cap, for v2 and v1 |
| `ieee_cis_score_test_days.py` | `model_v2_test_days`: days 152-182, scored once (`--rehearse` runs the same code on the calibration days and writes nothing) |
| `ieee_cis_v2_by_card_age.py` | `model_v2_by_card_age`: v2 and v1 on days 152-182 for cards seen before day 152 and new cards (report only) |
| `ieee_cis_v2_without_matured_labels.py` | `model_v2_without_matured_labels`: the same blend without the matured-label inputs, on days 152-182 (report only) |
| `ieee_cis_label_delay_check.py` | `model_v2_label_delay`: v2 on days 152-182 with labels arriving after 45, 60 or 90 days instead of 30 |
| `write_ieee_cis_model_v2_report.py` | `reports/ieee_cis/model_v2/REPORT.md`, from the sections above |
| `ieee_cis_kaggle_submission.py` | `.notes/ieee_submission.csv` for Kaggle's test set (needs Kaggle's test files; `--stand-in` checks the code without them) |
| `record_ieee_cis_kaggle_score.py` | `model_v2_kaggle`: the public and private scores Kaggle reported, with the date |
