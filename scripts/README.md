# scripts/

The analysis now runs as ten stages: `fraud run --dataset <name> --all` (code in
`src/fraud/stages/`, settings in `configs/<name>.yaml`). The scripts below stay
where they are because `results/metrics.json`, the frozen V1–V3 PaySim record,
names each one as the `_source` of its numbers. Moving them would break those
links. They still run, but nothing new should be added to them.

## Historical: produced the frozen V2/V3 record (do not rerun to change numbers)

| script | wrote | replaced by stage |
|---|---|---|
| `phase0_reproduce.py`, `record_v1_reported.py` | V1 numbers as reported, and reproduced | – |
| `run_protocol.py`, `phase3_summary.py`, `render_old_vs_new.py` | V2 protocol, `results/old_vs_new.md` | 05–07 |
| `phase4_autoencoder.py` | V2 autoencoder comparison | 05 |
| `phase5_rolling.py`, `phase5_fallback.py` | V2 label-delay and fallback studies | 08 |
| `v3_phase1.py` | V3 tuning, ladder and leaderboard | 05 |
| `v3_phase2.py` | V3 calibration and thresholds | 06 |
| `v3_phase3.py` | V3 held-out test (run once, 6 Nov 2026) | 07 |
| `rule_baselines.py` | rule baselines (also loaded by `tests/test_rule_baselines.py`) | 04 |
| `v3_explainability.py`, `v3_breakdown.py`, `v3_curves.py` | V3 SHAP, breakdown and curves | 09 |
| `run_monitoring.py`, `verify_features.py` | V3 drift report, feature check | 08, 03 |
| `register_model.py`, `register_v3.py`, `register_novelty_detector.py` | registry bundles v1–v3 | 10 |

`fraud reproduce --dataset paysim` recomputes every number these scripts
recorded, using the stage code, and checks them to within 1e-6
(`reports/paysim/REPRODUCTION.md`).

## Still current (service and demo tooling)

| script | use |
|---|---|
| `retrain.py` | scheduled retraining for the API |
| `benchmark_api.py`, `smoke_test.py` | API latency and smoke test |
| `make_demo_sample.py`, `build_demo_data.py`, `build_simulator_data.py` | demo data for the dashboard |
| `record_deployment.py` | records a deployment in the metrics file |
