"""Calibration and thresholds for IEEE-CIS model v2, with v2's costs and review caps.

On the calibration days (122-151) only:

1. Calibrate v2's proposed model: isotonic or Platt, chosen as for v1 and
   PaySim (Brier score on check days 145-151, and isotonic's zero-region
   margin of at least the odds margin).
2. Thresholds under v2's costs for each review cap (5%, 10%, 20%) and with no
   cap: the pair with the lowest worst-case cost within the x2 odds margin
   whose review rate is at most the cap.
3. The same for v1, with v1's own calibrator, so the two can be compared fairly.
4. v2 under v1's costs: stage 06's procedure (review 1, wrongful block 5, no cap).

Writes models/runs/ieee_cis/v2/decision.joblib (not in git) and the section
model_v2_decisions of results/ieee_cis/metrics.json.

    python scripts/ieee_cis_capped_decisions.py
"""

from __future__ import annotations

import joblib
import numpy as np

from fraud import capped_thresholds as ct
from fraud.calibration import calibration_metrics, fit_calibrator
from fraud.card_model_data import runs_dir
from fraud.evaluation import cost_report as v1_cost_report
from fraud.pipeline.config import load_config
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.pipeline.decisions import POINT_KEYS, decide, zero_region_margin
from fraud.protocol import _threshold_grid, choose_calibration
from fraud.results import record

SOURCE = "scripts/ieee_cis_capped_decisions.py"


def calibrate(raw, y, days, settings) -> dict:
    """Isotonic or Platt as for v1: Brier on the check days, then isotonic's zero-region margin."""
    first, last = settings["protocol"]["check_days"]["range"]
    check_days = list(range(first, last + 1))
    chosen = choose_calibration(raw, y, days, tuple(settings["calibration_methods"]), check_days)
    method, calibrator = chosen["method"], chosen["calibrator"]
    margin_check = None
    if method == "isotonic" and settings["isotonic_zero_region_rule"]:
        check = np.isin(days, check_days)
        early = fit_calibrator(raw[~check], y[~check], "isotonic")
        margin_check = zero_region_margin(raw[check], early.transform(raw[check]), y[check])
        if margin_check is None or margin_check["odds_factor"] < settings["odds_margin"]:
            method, calibrator = "platt", fit_calibrator(raw, y, "platt")
    return {"method": method, "calibrator": calibrator, "check_day_metrics": chosen["check_day_metrics"],
            "isotonic_zero_region_margin": margin_check}


def capped_points(y, probs, amounts, settings, grid_settings) -> dict:
    grid = _threshold_grid(probs, grid_settings)
    points = {}
    caps = [*settings["review_caps"], None]
    for cap in caps:
        choice = ct.choose(y, probs, amounts, settings["costs"], cap, grid,
                           odds_margin=settings["odds_margin"], margin_points=settings["margin_points"])
        report = ct.cost_report(y, probs, amounts, choice["t_review"], choice["t_block"], settings["costs"])
        name = "no_cap" if cap is None else f"cap_{cap:g}"
        points[name] = {**report, "review_cap": cap,
                        "worst_case_cost_within_margin": choice["worst_case_cost_within_margin"]}
    return points


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    settings = config["model_v2"]
    runs = runs_dir(config)
    scores = np.load(runs / "calibration_scores.npz")
    y, amounts, days = scores["y"], scores["amount"], scores["day"]
    models_section = StageContext(config, "v2", "decisions", log=print).section("model_v2_models")
    proposed = models_section["proposed"]
    raw = scores[proposed]

    v2_calibration = calibrate(raw, y, days, settings)
    probs = v2_calibration["calibrator"].transform(raw)
    v1_decision = joblib.load(config.resolve("models/runs/ieee_cis/decision.joblib"))
    v1_probs = v1_decision["calibrator"].transform(scores["v1"])
    grid_settings = config["decisions"]["threshold_grid"]

    v2_points = capped_points(y, probs, amounts, settings, grid_settings)
    v1_points = capped_points(y, v1_probs, amounts, settings, grid_settings)
    block_nothing = ct.cost_report(y, probs, amounts, ct.NEVER, ct.NEVER, settings["costs"])
    for name in v2_points:
        print(f"{name}: v2 cost {v2_points[name]['total_cost']:,.2f} (review {v2_points[name]['review_rate']:.2%}, "
              f"wrongful blocks {v2_points[name]['legit_blocked']}); v1 cost {v1_points[name]['total_cost']:,.2f}",
              flush=True)

    _, v1_costs_decision = decide(config, raw, y, amounts, days, proposed, None, log=lambda m: None)
    v1_costs_probs = v1_costs_decision["calibrator"].transform(raw)
    t = v1_costs_decision["thresholds"]
    v1_costs_point = v1_cost_report(y, v1_costs_probs, amounts, t["t_review"], t["t_block"])

    main_cap = f"cap_{settings['main_review_cap']:g}"
    decision = {
        "model": proposed,
        "calibrator": v2_calibration["calibrator"],
        "calibration": v2_calibration["method"],
        "thresholds_by_cap": {name: {"t_review": p["t_review"], "t_block": p["t_block"]} for name, p in v2_points.items()},
        "main": main_cap,
        "v1_thresholds_by_cap": {name: {"t_review": p["t_review"], "t_block": p["t_block"]} for name, p in v1_points.items()},
        "v1_costs": {"calibrator": v1_costs_decision["calibrator"], "calibration": v1_costs_decision["calibration"],
                     "thresholds": t},
        "fitted_on_days": settings["protocol"]["calibrate"]["range"],
    }
    joblib.dump(decision, runs / "decision.joblib")
    payload = {
        "model": settings["registry_version"],
        "proposed": proposed,
        "days": settings["protocol"]["calibrate"]["range"],
        "n_rows": int(len(y)), "n_fraud": int(y.sum()),
        "costs": settings["costs"],
        "threshold_rule": (f"lowest worst-case cost when the calibrated odds are scaled anywhere from "
                           f"1/{settings['odds_margin']:g}x to {settings['odds_margin']:g}x, with the review rate "
                           "at most the cap at the chosen thresholds"),
        "main_review_cap": settings["main_review_cap"],
        "calibration": {
            "method": v2_calibration["method"],
            "check_day_metrics": v2_calibration["check_day_metrics"],
            "isotonic_zero_region_margin": v2_calibration["isotonic_zero_region_margin"],
            "after": calibration_metrics(y, probs),
        },
        "v2": v2_points,
        "v1": {"calibration": v1_decision["calibration"], "points": v1_points},
        "block_nothing": block_nothing,
        "review_everything_cost": float(settings["costs"]["review"] * len(y)),
        "v2_under_v1_costs": {"calibration": v1_costs_decision["calibration"],
                              "point": {k: v1_costs_point[k] for k in POINT_KEYS}},
    }
    record("model_v2_decisions", payload, SOURCE, dataset="ieee_cis")


if __name__ == "__main__":
    main()
