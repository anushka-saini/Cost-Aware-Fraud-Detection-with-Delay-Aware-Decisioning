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
