"""The ten-stage pipeline end to end, in research mode, on synthetic data.

Runs every stage on a small generated CSV through the column-mapping
adapter, with tiny search budgets, in a temporary folder
(``FRAUD_OUTPUT_ROOT``), so nothing in the repository is written. It checks
the protocol mechanics, not any modelling result: the approval gate, the
frozen split, the run-once final test and the reports.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

N_DAYS = 24


def synthetic_csv(path, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(N_DAYS):
        n = 700
        seconds = np.sort(rng.integers(0, 86400, n)) + day * 86400
        card = rng.integers(0, 400, n)
        merchant = rng.integers(0, 60, n)
        kind = rng.choice(["online", "store", "atm"], n, p=[0.5, 0.4, 0.1])
        amount = np.round(rng.lognormal(3.5, 1.0, n), 2)
        # Fraud: more likely online, at night and for large amounts.
        hour = (seconds % 86400) / 3600
        logit = -6.0 + 1.5 * (kind == "online") + 1.2 * ((hour < 5) | (hour > 22)) + 0.9 * np.log1p(amount / 100)
        label = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        amount = np.where(label == 1, amount * 3, amount)
        rows.append(pd.DataFrame({"ts": seconds, "card": card, "shop": merchant, "kind": kind, "value": amount,
                                  "is_fraud": label, "device_score": rng.normal(label * 3.0, 1.0, n),
                                  "channel": rng.choice(["a", "b"], n)}))
    pd.concat(rows).to_csv(path, index=False)


def family(label, space, trials=2):
    return {"label": label, "trials": trials, "space": space}


def config_dict(raw_path, features_path, approved=True):
    lgb_space = {"n_estimators": 60, "learning_rate": {"float": [0.05, 0.2], "log": True}, "num_leaves": {"int": [7, 15]},
                 "max_depth": 4, "min_child_samples": 20, "subsample": 1.0, "subsample_freq": 1, "colsample_bytree": 1.0,
                 "reg_alpha": 0.0, "reg_lambda": 0.0, "scale_pos_weight": {"float": [1, 5]}}
    return {
        "name": "synthetic", "title": "Synthetic test data", "mode": "research",
        "protocol_status": "approved" if approved else "proposed",
        "data": {"adapter": "csv", "raw": str(raw_path), "features": str(features_path), "source": "generated",
                 "licence": "test data"},
        "adapter": {"columns": {"timestamp": "ts", "amount": "value", "label": "is_fraud", "sender_id": "card",
                                "recipient_id": "shop", "type": "kind"}, "timestamp_format": "seconds"},
        "columns": {"day": "day", "label": "label", "amount": "amount"},
        "audit": {"dense_share_of_median": 0.5},
        "periods": {"train": {"range": [0, 11]}, "tune": {"range": [12, 15]}, "calibrate": {"range": [16, 19]},
                    "test": {"range": [20, 23]}},
        "folds": [{"train": {"range": [0, 11]}, "validate": {"range": [12, 15]}}],
        "check_days": [18, 19],
        "costs": {"missed_fraud": "amount", "false_block": 5.0, "review": 1.0},
        "seeds": {"selection": [42], "final": [42, 1], "search": 42},
        "statistics": {"n_bootstrap": 20, "bootstrap_seed": 42, "significance": 0.05},
        "features": {"builder": "generic", "encode_fit_period": "train", "time_of_day": True, "type_one_hot": True,
                     "history": {"sender": {"windows_hours": [24]}, "recipient": {"windows_hours": [24]}},
                     "pair_novelty": True, "passthrough_numeric": ["device_score"], "passthrough_categorical": ["channel"],
                     "leakage": {"prefix_rows": 6000, "single_feature_alert": 0.99}},
        "rules": {"design_periods": ["train", "tune"],
                  "definitions": [{"key": "large_amount", "label": "Large amount",
                                   "description": "amount at or above the cut-off",
                                   "when": "amount >= {cut_off}",
                                   "cut_off_search": {"among": "amount > 0", "column": "amount", "percentiles": [80, 100],
                                                      "decimals": 2, "tier": "REVIEW", "objective": "self"}}]},
        "models": {"reference": "lightgbm", "baseline": "logreg", "not_eligible": [], "neural": [],
                   "net_validation_legit_share": 0.25, "pruner_startup_trials": 1, "run": ["logreg", "lightgbm"],
                   "families": {"logreg": family("Logistic regression", {"C": {"float": [0.01, 1], "log": True},
                                                                         "fraud_weight": {"float": [1, 5]}}),
                                "lightgbm": family("LightGBM", lgb_space)}},
        "decisions": {"calibration_methods": ["isotonic", "platt"], "check_calibration": "platt",
                      "isotonic_zero_region_rule": True, "odds_margin": 2.0, "margin_points": 3,
                      "robustness_deltas": [0.05], "robustness_odds_factors": [0.5, 2.0],
                      "threshold_grid": {"quantile_candidates": 50, "linear_points": 21, "linear_decimals": 2,
                                         "log_low": 1.0e-5, "log_points": 11},
                      "blind_spot_score": 0.001},
        "final_test": {"challenger": "proposed", "incumbent": "best_rule",
                       "rule": "Replace the best rule only if the model's test cost is significantly lower.",
                       "conditions": [{"metric": "cost", "versus": "incumbent", "require": "significantly_lower"}]},
        "robustness": {"reference_period": "train", "periods": ["tune", "calibrate", "test"], "psi_warning": 0.1,
                       "psi_alert": 0.25, "rate_band": [0.5, 2.0],
                       "stress": {"period": "test", "features": ["amount"], "multiply": [2.0], "add": []},
                       "refits": True, "refit_seeds": [42], "label_delay_days": [0, 3]},
        "explain": {"period": "calibrate", "n_legit_sample": 2000, "sample_seed": 7,
                    "groups": {"type": {"column": "group_type"}}},
        "package": {"registry_name": "fraud_scorer_test"},
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    synthetic_csv(raw)
    monkeypatch.setenv("FRAUD_OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(tmp_path / "models"))
    from fraud.config import get_settings
    get_settings.cache_clear()
    yield tmp_path, raw
    get_settings.cache_clear()


def write_config(tmp_path, raw, approved=True):
    path = tmp_path / f"synthetic_{'a' if approved else 'p'}.yaml"
    path.write_text(yaml.safe_dump(config_dict(raw, tmp_path / "features.parquet", approved)), encoding="utf-8")
    from fraud.pipeline.config import load_config
    return load_config(str(path))


def test_proposed_protocol_is_not_frozen(workspace):
    from fraud.cli import run_stage
    tmp_path, raw = workspace
    config = write_config(tmp_path, raw, approved=False)
    run_stage(config, "01")
    with pytest.raises(SystemExit, match="protocol_status"):
        run_stage(config, "02")
    assert not (tmp_path / "out" / "results" / "synthetic" / "splits.json").exists()


def test_all_stages_research_mode(workspace):
    pytest.importorskip("optuna", reason="the model search needs the research extra")
    from fraud.cli import assemble_report, run_stage
    from fraud.stages import IDS
    tmp_path, raw = workspace
    config = write_config(tmp_path, raw)
    for stage_id in IDS:
        run_stage(config, stage_id)
    out = tmp_path / "out"
    metrics = json.loads((out / "results" / "synthetic" / "metrics.json").read_text(encoding="utf-8"))
    for section in ("audit", "splits", "features", "baselines", "leaderboard", "decisions", "final_test", "robustness",
                    "explanations", "package"):
        assert section in metrics, section
        assert metrics[section]["_source"].startswith("fraud run --dataset synthetic")

    # Stage 03 found no feature that reads later rows.
    assert metrics["features"]["prefix_rebuild"]["model_features_using_later_rows"] == []
    # The final test ran once, on the test days only, against the best rule.
    final = metrics["final_test"]
    assert final["days"] == list(range(20, 24))
    assert final["incumbent_name"] == metrics["baselines"]["best_rule"]
    with pytest.raises(SystemExit, match="not run twice"):
        run_stage(config, "07", force=True)
    # The protocol cannot change once frozen.
    changed = config_dict(raw, tmp_path / "features.parquet")
    changed["costs"]["review"] = 2.0
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    from fraud.pipeline.config import load_config
    with pytest.raises(SystemExit, match="differs"):
        run_stage(load_config(str(path)), "02", force=True)

    # Rerunning an unchanged stage is skipped.
    assert run_stage(config, "04") == {"skipped": True}
    report = assemble_report(config)
    text = open(report, encoding="utf-8").read()
    for stage_id in IDS:
        assert f"## {stage_id} " in text
    assert (out / "reports" / "synthetic" / "MODEL_CARD.md").exists()

    # A model that wins is registered under its dataset, and loads.
    package = metrics["package"]
    assert package["registered"] == final["replace_incumbent"]
    if package["registered"]:
        from fraud.registry import load_bundle
        bundle = load_bundle("fraud_scorer_test", dataset="synthetic")
        assert bundle["thresholds"] == {"t_review": metrics["decisions"]["safe_point"]["t_review"],
                                        "t_block": metrics["decisions"]["safe_point"]["t_block"]}
