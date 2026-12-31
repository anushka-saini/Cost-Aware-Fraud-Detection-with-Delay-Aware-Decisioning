"""Sensitivity checks on the IEEE-CIS test days, after the one-time final test.

None of this changes the final test's verdict, which stays on review cost 1.

1. Thresholds for other review costs. Stage 06's procedure (calibration
   method, odds margin, check days) is run again on the calibration days with
   a review priced at 5 and at 10, and the thresholds it picks are scored on
   the test days. Review cost 1 is run too, and must give stage 06's thresholds.
2. Logistic regression on the test days: PR-AUC and ROC-AUC with bootstrap
   intervals, next to LightGBM and the best rule in the final test.

Writes results/ieee_cis/metrics.json, section test_day_sensitivity.

    python scripts/ieee_cis_sensitivity_checks.py
"""

from __future__ import annotations

import joblib
import numpy as np

from fraud.evaluation import cost_report, pr_auc_with_ci, roc_auc_with_ci
from fraud.models import predict_fraud_proba
from fraud.pipeline.config import load_config
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.pipeline.dataset import load_frame, xy
from fraud.pipeline.decisions import ALLOW_ALL, POINT_KEYS, decide
from fraud.results import record

SOURCE = "scripts/ieee_cis_sensitivity_checks.py"
REVIEW_COSTS = (1.0, 5.0, 10.0)


def ensemble_scores(run: dict, frame) -> np.ndarray:
    X = frame[run["features"]]
    return np.mean([predict_fraud_proba(model, X) for model in run["models"].values()], axis=0)


def point(y, probs, amounts, thresholds, review_cost) -> dict:
    report = cost_report(y, probs, amounts, thresholds["t_review"], thresholds["t_block"], cost_review=review_cost)
    return {k: report[k] for k in POINT_KEYS}


def main():
    config = load_config("ieee_cis")
    ctx = StageContext(config, "sensitivity", "checks", log=print)
    runs = ctx.runs_dir
    proposed = ctx.section("leaderboard")["proposed"]
    stage_06 = joblib.load(runs / "decision.joblib")
    calibration_days = ctx.load_arrays("comparison_scores.npz")
    raw_cal, y_cal = calibration_days[proposed], calibration_days["y"]
    amounts_cal, days_cal = calibration_days["amount"], calibration_days["day"]

    lightgbm = joblib.load(runs / f"{proposed}.joblib")
    logreg = joblib.load(runs / "logreg.joblib")
    columns = list(dict.fromkeys([*lightgbm["features"], *logreg["features"]]))
    frame = load_frame(config, columns, ["test"])
    _, y_test = xy(frame, config, config.days("test"), columns)
    amounts_test = frame[config.amount_column].to_numpy()
    raw_test = ensemble_scores(lightgbm, frame)

    rows = []
    with dataset_settings(config) as settings:
        for review_cost in REVIEW_COSTS:
            settings.cost_review = review_cost
            _, decision = decide(config, raw_cal, y_cal, amounts_cal, days_cal, proposed, None, log=lambda m: None)
            thresholds = decision["thresholds"]
            probs_cal = decision["calibrator"].transform(raw_cal)
            probs_test = decision["calibrator"].transform(raw_test)
            block_nothing = cost_report(y_test, probs_test, amounts_test, *ALLOW_ALL, cost_review=review_cost)
            rows.append({
                "review_cost": review_cost, "calibration": decision["calibration"], "thresholds": thresholds,
                "calibration_days": point(y_cal, probs_cal, amounts_cal, thresholds, review_cost),
                "test_days": point(y_test, probs_test, amounts_test, thresholds, review_cost),
                "test_days_block_nothing_cost": block_nothing["total_cost"],
                "test_days_review_everything_cost": float(review_cost * len(y_test)),
            })
            print(f"review cost {review_cost:g}: review >= {thresholds['t_review']:.6g}, block >= {thresholds['t_block']:.4g}, "
                  f"test cost {rows[-1]['test_days']['total_cost']:,.2f}", flush=True)
        settings.cost_review = config.cost_review
        logreg_raw = ensemble_scores(logreg, frame)
        logreg_test = {
            "pr_auc": pr_auc_with_ci(y_test, logreg_raw),
            "roc_auc": roc_auc_with_ci(y_test, logreg_raw),
            "n_rows": int(len(y_test)),
            "n_fraud": int(y_test.sum()),
        }

    if rows[0]["thresholds"] != stage_06["thresholds"]:
        raise SystemExit(f"review cost 1 gave {rows[0]['thresholds']}, but stage 06 approved {stage_06['thresholds']}")

    payload = {
        "note": "after the one-time final test; the verdict stays on review cost 1 and none of this changes it",
        "thresholds_by_review_cost": {
            "rule": "stage 06's procedure, run on the calibration days with the review priced differently",
            "check": "review cost 1 reproduces stage 06's thresholds",
            "rows": rows,
        },
        "logistic_regression_on_test_days": logreg_test,
    }
    record("test_day_sensitivity", payload, SOURCE, dataset="ieee_cis")


if __name__ == "__main__":
    main()
