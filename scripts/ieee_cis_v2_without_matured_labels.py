"""IEEE-CIS model v2 without its matured-label inputs, to show how much of v2's gain rests on them.

A report-only check: the registered v2, its thresholds and its verdict are
unchanged, and nothing here is used to choose anything. The same blend
(the same families, settings, seeds and weights) is fitted on days 1-121
without card_matured_rows, card_matured_frauds and card_matured_fraud_share.
It is calibrated and given thresholds on days 122-151 exactly as v2 was, then
scored on days 152-182 next to v2 and v1.

Each seed's scores are saved under models/runs/ieee_cis/v2/without_matured_labels/
(not in git) as it finishes, so a stopped run picks up where it left off.

    python scripts/ieee_cis_v2_without_matured_labels.py
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from fraud import capped_thresholds as ct
from fraud.card_model_data import load_frame, period_mask, runs_dir
from fraud.evaluation import paired_bootstrap_difference, paired_cost_difference, pr_auc_with_ci, roc_auc_with_ci
from fraud.models import predict_fraud_proba
from fraud.pipeline.config import load_config
from fraud.pipeline.context import dataset_settings
from fraud.results import record
from fraud.tuning import build_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ieee_cis_capped_decisions import calibrate, capped_points  # noqa: E402
from ieee_cis_v2_by_card_age import by_card_age, card_age  # noqa: E402

SOURCE = "scripts/ieee_cis_v2_without_matured_labels.py"
MATURED = ["card_matured_rows", "card_matured_frauds", "card_matured_fraud_share"]


def percentile_against(reference_sorted, scores):
    return np.searchsorted(reference_sorted, scores, side="right") / len(reference_sorted)


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    v2 = config["model_v2"]
    protocol = v2["protocol"]
    runs = runs_dir(config)
    out_dir = runs / "without_matured_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned = json.loads((runs / "tuned_settings.json").read_text(encoding="utf-8"))
    features = [f for f in tuned["features"] if f not in MATURED]
    weights = tuned["blend_weights"] if tuned["proposed"] == "blend" else {tuned["proposed"]: 1.0}
    families = [family for family, weight in weights.items() if weight > 0]

    frame = load_frame(config, features)
    train = period_mask(frame["day"], protocol["final_train"])
    calibrate_rows = period_mask(frame["day"], protocol["calibrate"])
    test = period_mask(frame["day"], protocol["test"])
    X_train, y_train = frame.loc[train, features], frame.loc[train, "label"].to_numpy()
    X_cal, X_test = frame.loc[calibrate_rows, features], frame.loc[test, features]
    y_cal, y = frame.loc[calibrate_rows, "label"].to_numpy(), frame.loc[test, "label"].to_numpy()
    days_cal = frame.loc[calibrate_rows, "day"].to_numpy()
    amounts_cal, amounts = frame.loc[calibrate_rows, "amount"].to_numpy(), frame.loc[test, "amount"].to_numpy()
    del frame
    gc.collect()

    saved = np.load(runs / "test_days.npz")
    if not (np.array_equal(saved["y"], y) and np.array_equal(saved["amount"], amounts)):
        raise SystemExit("the saved v2 test-day scores do not line up with these rows")
    print(f"{len(features)} inputs; {len(y_train):,} training rows", flush=True)

    cal_scores, test_scores = {}, {}
    for family in families:
        by_seed_cal, by_seed_test = [], []
        for seed in v2["models"][family]["final_seeds"]:
            path = out_dir / f"{family}_seed_{seed}.npz"
            if not path.exists():
                model = build_model(family, tuned["settings"][family], seed).fit(X_train, y_train)
                np.savez(path, calibrate=predict_fraud_proba(model, X_cal), test=predict_fraud_proba(model, X_test))
                del model
                gc.collect()
                print(f"  {family} seed {seed} done", flush=True)
            scores = np.load(path)
            by_seed_cal.append(scores["calibrate"])
            by_seed_test.append(scores["test"])
        cal_scores[family] = np.mean(by_seed_cal, axis=0)
        test_scores[family] = np.mean(by_seed_test, axis=0)
    del X_train, X_cal, X_test
    gc.collect()

    if len(families) > 1:
        references = {f: np.sort(cal_scores[f]) for f in families}
        raw_cal = sum(weights[f] * percentile_against(references[f], cal_scores[f]) for f in families)
        raw = sum(weights[f] * percentile_against(references[f], test_scores[f]) for f in families)
    else:
        raw_cal, raw = cal_scores[families[0]], test_scores[families[0]]

    calibration = calibrate(raw_cal, y_cal, days_cal, v2)
    probs_cal = calibration["calibrator"].transform(raw_cal)
    points = capped_points(y_cal, probs_cal, amounts_cal, v2, config["decisions"]["threshold_grid"])
    probs = calibration["calibrator"].transform(raw)

    decision = joblib.load(runs / "decision.joblib")
    main_cap = decision["main"]
    costs = v2["costs"]
    t_main = {k: points[main_cap][k] for k in ("t_review", "t_block")}
    t_v2 = decision["thresholds_by_cap"][main_cap]
    t_v1 = decision["v1_thresholds_by_cap"][main_cap]
    report = ct.cost_report(y, probs, amounts, t_main["t_review"], t_main["t_block"], costs)
    row_costs = ct.row_costs(y, probs, amounts, t_main["t_review"], t_main["t_block"], costs)
    v2_row_costs = ct.row_costs(y, saved["v2_probs"], amounts, t_v2["t_review"], t_v2["t_block"], costs)
    v1_row_costs = ct.row_costs(y, saved["v1_probs"], amounts, t_v1["t_review"], t_v1["t_block"], costs)

    v2_pr = pr_auc_with_ci(y, saved["v2_raw"])["pr_auc"]
    v1_pr = pr_auc_with_ci(y, saved["v1_raw"])["pr_auc"]
    without_pr = pr_auc_with_ci(y, raw)
    share_of_gain = (v2_pr - without_pr["pr_auc"]) / (v2_pr - v1_pr)
    print(f"without matured labels: PR-AUC {without_pr['pr_auc']:.4f} (v2 {v2_pr:.4f}, v1 {v1_pr:.4f}); "
          f"cost at the main cap {report['total_cost']:,.2f}", flush=True)

    record("model_v2_without_matured_labels", {
        "model": f"{v2['registry_version']} without its matured-label inputs",
        "note": "report only: the registered v2, its thresholds and its verdict are unchanged; nothing was chosen here",
        "removed_inputs": MATURED,
        "n_features": len(features),
        "families": families,
        "weights": weights,
        "trained_on_days": protocol["final_train"]["range"],
        "calibrated_on_days": protocol["calibrate"]["range"],
        "days": protocol["test"]["range"],
        "calibration_days": {"pr_auc": pr_auc_with_ci(y_cal, raw_cal), "roc_auc": roc_auc_with_ci(y_cal, raw_cal),
                             "calibration": calibration["method"]},
        "test_days": {
            "pr_auc": without_pr,
            "roc_auc": roc_auc_with_ci(y, raw),
            "v2_minus_this": paired_bootstrap_difference(y, saved["v2_raw"], raw),
            "this_minus_v1": paired_bootstrap_difference(y, raw, saved["v1_raw"]),
            "share_of_v2_pr_auc_gain_over_v1_lost_without_them": share_of_gain,
            "at_main_cap": {k: report[k] for k in ("total_cost", "n_fraud", "fraud_caught", "recall", "review_rate",
                                                   "legit_blocked")},
            "review_cap": float(main_cap.removeprefix("cap_")),
            "thresholds": t_main,
            "this_minus_v2_cost": paired_cost_difference(row_costs, v2_row_costs),
            "this_minus_v1_cost": paired_cost_difference(row_costs, v1_row_costs),
            "by_card_age": by_card_age(y, raw, probs, amounts, t_main, costs, card_age(config, protocol["test"])),
        },
    }, SOURCE, dataset="ieee_cis")


if __name__ == "__main__":
    main()
