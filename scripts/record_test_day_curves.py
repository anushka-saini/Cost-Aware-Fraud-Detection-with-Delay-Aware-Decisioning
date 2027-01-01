"""Record PR and ROC curve points on each model's test days, for the dashboard's Results page.

PaySim model v3 on days 14-16, scored as stage 07 scored them; IEEE-CIS v1 and
v2 on days 152-182, from the scores saved when v2's test days were scored. The
script stops unless each curve's PR-AUC is exactly the recorded one, so the
curves belong to the recorded results. It also records IEEE-CIS v2's
decisions by day at the main review cap, for the Overview and Monitoring pages.

Writes the section test_day_curves of results/paysim/metrics.json and
model_v2_test_day_curves of results/ieee_cis/metrics.json.

    python scripts/record_test_day_curves.py
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import joblib
import numpy as np

from fraud import capped_thresholds as ct
from fraud.card_model_data import runs_dir
from fraud.evaluation import pr_auc
from fraud.pipeline.config import load_config
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.pipeline.dataset import feature_columns, load_frame, xy
from fraud.results import record
from fraud.stages.s07_final_test import ensemble

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_roc_curves import pr_points, roc_points  # noqa: E402

SOURCE = "scripts/record_test_day_curves.py"


def same_as_recorded(name: str, y, scores, recorded: float) -> None:
    value = pr_auc(y, scores)
    if value != recorded:
        raise SystemExit(f"{name}: PR-AUC {value!r} is not the recorded {recorded!r}")


def curves(y, scores) -> dict:
    return {"pr": pr_points(y, scores), "roc": roc_points(y, scores)}


def paysim():
    config = load_config("paysim")
    with dataset_settings(config):
        ctx = StageContext(config, "curves", "test-day curves", log=print)
        final = ctx.section("final_test_reproduction")
        run = joblib.load(config.resolve(f"{config['frozen']['runs']}/{config['final_test']['challenger']}.joblib"))
        columns = list(dict.fromkeys([*run["features"], *feature_columns(config)]))
        frame = load_frame(config, columns, ["test"])
        X, y = xy(frame, config, config.days("test"), columns)
        del frame
        gc.collect()
        raw = ensemble(run["models"], X[run["features"]])
        del X
        gc.collect()
        same_as_recorded("PaySim v3", y, raw, final["challenger"]["pr_auc"]["pr_auc"])
        record("test_day_curves", {
            "days": config.days("test"),
            "n_rows": int(len(y)), "n_fraud": int(y.sum()),
            "pr_note": "precision is interpolated: the best precision at this recall or higher",
            "roc_note": "true-positive rate at false-positive rates spaced on a log scale",
            "models": {"v3": {"label": "PaySim model v3", **curves(y, raw)}},
        }, SOURCE, dataset="paysim")
        print(f"PaySim v3: {len(y):,} rows, curves recorded", flush=True)


def by_day(y, probs, amounts, days, thresholds, costs) -> list[dict]:
    out = []
    for day in np.unique(days):
        mask = days == day
        report = ct.cost_report(y[mask], probs[mask], amounts[mask], thresholds["t_review"], thresholds["t_block"],
                                costs)
        tier = np.where(probs[mask] >= thresholds["t_block"], "block",
                        np.where(probs[mask] >= thresholds["t_review"], "review", "approve"))
        out.append({
            "day": int(day),
            "n_rows": int(mask.sum()), "n_fraud": int(y[mask].sum()),
            "approve": int((tier == "approve").sum()), "review": int((tier == "review").sum()),
            "block": int((tier == "block").sum()),
            "fraud_caught": report["fraud_caught"], "legit_blocked": report["legit_blocked"],
            "review_rate": report["review_rate"], "total_cost": report["total_cost"],
        })
    return out


def ieee_cis():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        v2 = config["model_v2"]
        runs = runs_dir(config)
        saved = np.load(runs / "test_days.npz")
        decision = joblib.load(runs / "decision.joblib")
        test = StageContext(config, "curves", "test-day curves", log=print).section("model_v2_test_days")
        y = saved["y"]
        same_as_recorded("IEEE-CIS v2", y, saved["v2_raw"], test["ranking"]["v2"]["pr_auc"]["pr_auc"])
        same_as_recorded("IEEE-CIS v1", y, saved["v1_raw"], test["ranking"]["v1"]["pr_auc"]["pr_auc"])
        main_cap = decision["main"]
        record("model_v2_test_day_curves", {
            "days": v2["protocol"]["test"]["range"],
            "n_rows": int(len(y)), "n_fraud": int(y.sum()),
            "pr_note": "precision is interpolated: the best precision at this recall or higher",
            "roc_note": "true-positive rate at false-positive rates spaced on a log scale",
            "models": {"v2": {"label": "IEEE-CIS model v2", **curves(y, saved["v2_raw"])},
                       "v1": {"label": "IEEE-CIS model v1", **curves(y, saved["v1_raw"])}},
            "review_cap": float(main_cap.removeprefix("cap_")),
            "thresholds": decision["thresholds_by_cap"][main_cap],
            "by_day": by_day(y, saved["v2_probs"], saved["amount"], saved["day"],
                             decision["thresholds_by_cap"][main_cap], v2["costs"]),
        }, SOURCE, dataset="ieee_cis")
        print(f"IEEE-CIS v1 and v2: {len(y):,} rows, curves and decisions by day recorded", flush=True)


def main():
    ieee_cis()
    paysim()


if __name__ == "__main__":
    main()
