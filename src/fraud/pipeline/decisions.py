"""Stage 06: calibration, thresholds with a safety margin, and the cost cliff.

The model v3 recipe (``scripts/calibration_and_thresholds.py``), on the calibration period:

1. Calibrate (isotonic or Platt, whichever generalises better from the
   period's earlier days to its check day, by Brier score).
2. If isotonic wins, check its zero region: it gives many rows a probability
   of exactly 0, so the real margin is how far the lowest-scoring fraud sits
   above that region (in odds of the raw score). Below the required odds
   margin, isotonic is rejected and Platt is used.
3. Thresholds: the pair whose worst-case cost is lowest when the calibrated
   odds are scaled anywhere within the margin.
4. The cliff: how far the review threshold is from letting the next fraud through.
5. Baselines: block nothing, review everything, and the incumbent model if any.
6. The whole recipe again out of sample: fitted on the earlier days, cost on the check day.
"""

from __future__ import annotations

import numpy as np

from fraud.calibration import calibration_metrics, fit_calibrator
from fraud.evaluation import cost_report
from fraud.protocol import calibrate_and_threshold, choose_thresholds, decision_settings

POINT_KEYS = ("t_review", "t_block", "total_cost", "fraud_allowed", "fraud_allowed_amount", "fraud_reviewed",
              "fraud_blocked", "legit_reviewed", "legit_reviewed_pct", "legit_blocked", "block_precision",
              "block_recall", "block_f1")
ALLOW_ALL = (2.0, 2.0)       # thresholds above every probability: everything allowed
REVIEW_ALL = (0.0, 2.0)      # everything reviewed, nothing blocked


def odds(p):
    return p / (1 - p)


def distance_to_cliff(y, probs, amounts, t_review, t_block):
    fraud_probs = probs[y == 1]
    caught = fraud_probs[fraud_probs >= t_review]
    if len(caught) == 0:
        return None
    cliff = float(caught.min())
    just_past = cost_report(y, probs, amounts, np.nextafter(cliff, 1.0), t_block)
    at_choice = cost_report(y, probs, amounts, t_review, t_block)
    return {
        "review_threshold": float(t_review),
        "cliff": cliff,
        "odds_factor_to_cliff": float(odds(cliff) / odds(t_review)) if t_review > 0 else None,
        "cost_at_threshold": at_choice["total_cost"],
        "cost_just_past_cliff": just_past["total_cost"],
        "extra_fraud_allowed_past_cliff": just_past["fraud_allowed"] - at_choice["fraud_allowed"],
    }


def zero_region_margin(raw, probs, y):
    positive = raw[probs > 0]
    if len(positive) == 0:
        return None
    boundary = float(positive.min())
    lowest_fraud = float(raw[y == 1].min())
    between = (raw >= boundary) & (raw < lowest_fraud) & (y == 0)
    return {
        "zero_boundary_raw_score": boundary,
        "lowest_fraud_raw_score": lowest_fraud,
        "odds_factor": float(odds(lowest_fraud) / odds(boundary)),
        "legit_rows_between": int(between.sum()),
    }


def decide(config, raw, y, amounts, days, proposed: str, incumbent: dict | None = None, log=print) -> tuple[dict, dict]:
    """Returns (payload for metrics.json, decision = calibrator + thresholds)."""
    raw, y, amounts, days = (np.asarray(a) for a in (raw, y, amounts, days))
    settings = decision_settings(config)
    margin = settings["odds_margin"]
    methods = tuple(config["decisions"]["calibration_methods"])
    check = np.isin(days, config.check_days)
    fit = ~check

    chosen = calibrate_and_threshold(raw, y, amounts, days, methods, config.check_days, **settings)
    probs = chosen["calibrator"].transform(raw)

    margins = None
    if chosen["calibration"]["method"] == "isotonic" and config["decisions"].get("isotonic_zero_region_rule", True):
        early = fit_calibrator(raw[fit], y[fit], "isotonic")
        margins = {
            "note": ("isotonic gives many rows a probability of exactly 0, so the odds-based cliff is not a useful "
                     "margin; this measures the gap on the raw model score instead"),
            "required_odds_factor": margin,
            "in_sample": zero_region_margin(raw, probs, y),
            "check_day_out_of_sample": zero_region_margin(raw[check], early.transform(raw[check]), y[check]),
        }
        out_of_sample = margins["check_day_out_of_sample"]
        if out_of_sample is None or out_of_sample["odds_factor"] < margin:
            calibrator = fit_calibrator(raw, y, "platt")
            probs = calibrator.transform(raw)
            chosen = {
                "calibrator": calibrator,
                "calibration": {**chosen["calibration"], "method": "platt",
                                "isotonic_rejected_because": (
                                    f"its check-day zero-region margin is x{out_of_sample['odds_factor']:.2f}, below "
                                    f"the x{margin:.0f} the thresholds must survive"
                                    if out_of_sample else "no check-day margin could be measured"),
                                "eval_2_after": calibration_metrics(y, probs)},
                "thresholds_eval_2": choose_thresholds(y, probs, amounts, **settings),
            }
    safe, plain = chosen["thresholds_eval_2"]["robust"], chosen["thresholds_eval_2"]["plain"]
    log(f"calibration: {chosen['calibration']['method']}; review >= {safe['t_review']:.6g}, block >= {safe['t_block']:.4g}, "
        f"cost {safe['total_cost']:,.2f}")

    baselines = {"block_nothing": cost_report(y, probs, amounts, *ALLOW_ALL),
                 "review_everything": cost_report(y, probs, amounts, *REVIEW_ALL)}
    incumbent_probs = None
    if incumbent:
        incumbent_probs = incumbent["calibrator"].transform(incumbent["raw"])
        t = incumbent["thresholds"]
        baselines[incumbent["name"]] = cost_report(y, incumbent_probs, amounts, t["t_review"], t["t_block"])

    def check_day(scores, method):
        calibrator = fit_calibrator(scores[fit], y[fit], method)
        p = calibrator.transform(scores)
        s = choose_thresholds(y[fit], p[fit], amounts[fit], **settings)["robust"]
        point = cost_report(y[check], p[check], amounts[check], s["t_review"], s["t_block"])
        result = {k: point[k] for k in POINT_KEYS}
        result["check_day_frauds_given_zero"] = int(((p[check] == 0) & (y[check] == 1)).sum())
        return result

    payload = {
        "proposed_model": proposed,
        "calibration": chosen["calibration"],
        "threshold_rule": (f"lowest worst-case cost when the calibrated odds are scaled anywhere from 1/{margin:g}x "
                           f"to {margin:g}x"),
        "safe_point": {k: safe[k] for k in POINT_KEYS},
        "safe_point_worst_case_cost": safe["worst_case_cost_within_margin"],
        "plain_cheapest_point": {k: plain[k] for k in POINT_KEYS},
        "cliff_safe": distance_to_cliff(y, probs, amounts, safe["t_review"], safe["t_block"]),
        "cliff_plain": distance_to_cliff(y, probs, amounts, plain["t_review"], plain["t_block"]),
        "robustness": safe["robustness"],
        "baselines": {name: {k: point[k] for k in POINT_KEYS} for name, point in baselines.items()},
        "check_day_test": {
            "note": "calibration and thresholds fitted on the period's earlier days, cost measured on the check day",
            "proposed": {m: check_day(raw, m) for m in methods},
        },
    }
    if incumbent:
        t = incumbent["thresholds"]
        payload["incumbent_cliff"] = distance_to_cliff(y, incumbent_probs, amounts, t["t_review"], t["t_block"])
        payload["check_day_test"][incumbent["name"]] = {m: check_day(np.asarray(incumbent["raw"]), m) for m in methods}
    if margins:
        payload["isotonic_zero_region_margin"] = margins
    decision = {"model": proposed, "calibrator": chosen["calibrator"], "calibration": chosen["calibration"]["method"],
                "thresholds": {"t_review": float(safe["t_review"]), "t_block": float(safe["t_block"])},
                "fitted_on_days": config.days("calibrate")}
    return payload, decision
