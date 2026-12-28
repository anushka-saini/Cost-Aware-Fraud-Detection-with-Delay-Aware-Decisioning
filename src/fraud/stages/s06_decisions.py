"""06 Decisions: calibration and cost thresholds with a safety margin.

Takes the model stage 05 proposed and, on the calibration period only,
chooses its calibration and its REVIEW / BLOCK thresholds, measures how far
the review threshold sits from the cost cliff, and repeats the recipe out of
sample on the check day (``fraud.pipeline.decisions``). The calibrator and
thresholds are saved for the final test, which uses exactly them.

Frozen mode (PaySim): the same code on model v3's recomputed scores must give model v3's
calibrator and thresholds (``models/runs/model_comparison/decision.joblib``) and every
number of the record's ``calibration_and_thresholds``.
"""

from __future__ import annotations

import joblib
import numpy as np

from fraud.pipeline.decisions import decide
from fraud.pipeline.report import days_text, fmt, table
from fraud.stages.s02_splits import check_frozen

TITLE = "Decisions"
QUESTION = "Calibration and cost thresholds with a safety margin"
SECTIONS = ["decisions", "costs", "check_day", "check_days", "periods", "statistics", "frozen"]
UPSTREAM = ["leaderboard"]
ALIASES = {"day_13_check": "check_day_test", "day_13_frauds_given_zero": "check_day_frauds_given_zero",
           "v2_cliff": "incumbent_cliff", "days_11_13_in_sample": "in_sample", "day_13_out_of_sample": "check_day_out_of_sample",
           "day13_check": "check_day_metrics"}


def files(ctx):
    return [ctx.runs_dir / "comparison_scores.npz"]


def incumbent_for(ctx, scores) -> dict | None:
    config = ctx.config
    if not config.frozen:
        return None
    from fraud.registry import load_bundle
    inc = config["frozen"]["incumbent"]
    bundle = load_bundle(*inc["bundle"])
    return {"name": inc["name"], "raw": scores[inc["name"]], "calibrator": bundle["calibrator"],
            "thresholds": bundle["thresholds"]}


def run(ctx):
    config = ctx.config
    if not config.frozen:
        check_frozen(ctx)
    proposed = ctx.section("leaderboard")["proposed"]
    if proposed == "stacked":
        raise SystemExit("The stacked ensemble was proposed. Its scores on the period's earlier days are in sample, "
                         "so calibrating on the whole period would not be honest: agree how to calibrate it first.")
    scores = ctx.load_arrays("comparison_scores.npz")
    y, amounts, days = scores["y"], scores["amount"], scores["day"]
    payload, decision = decide(config, scores[proposed], y, amounts, days, proposed, incumbent_for(ctx, scores), log=ctx.log)
    payload["data"] = "the calibration period (the thresholds are chosen on it, so these costs are in sample)"
    joblib.dump({**decision, "source": ctx.source}, ctx.runs_dir / "decision.joblib")
    ctx.record("decisions", payload)

    out = {"calibration": decision["calibration"], "thresholds": decision["thresholds"]}
    if config.frozen:
        from fraud.pipeline.reproduce import compare
        v3 = joblib.load(config.resolve(config["frozen"]["decision_file"]))
        a, b = decision["calibrator"], v3["calibrator"]
        probe = np.geomspace(1e-9, 1 - 1e-9, 200)
        calibrator_check = {
            "method_same": decision["calibration"] == v3["calibration"],
            "thresholds_same": decision["thresholds"] == v3["thresholds"],
            "max_abs_difference_on_200_scores": float(np.max(np.abs(a.transform(probe) - b.transform(probe)))),
        }
        calibrator_check["passed"] = (calibrator_check["method_same"] and calibrator_check["thresholds_same"]
                                      and calibrator_check["max_abs_difference_on_200_scores"] <= 1e-6)
        reproduction = {"calibration_and_thresholds": compare(ctx.legacy_record()["calibration_and_thresholds"], payload, aliases=ALIASES),
                        "final_calibrator_and_thresholds": calibrator_check}
        ctx.record("reproduction_06", reproduction)
        out["reproduction"] = {k: v["passed"] for k, v in reproduction.items()}
    write_report(ctx, payload)
    return out


def write_report(ctx, payload):
    safe, plain, cliff = payload["safe_point"], payload["plain_cheapest_point"], payload["cliff_safe"]
    calibration = payload["calibration"]
    rows = [["safe (deployed rule)", safe["t_review"], safe["t_block"], safe["total_cost"], safe["fraud_allowed"],
             fmt(safe["legit_reviewed_pct"], "pct"), safe["legit_blocked"]],
            ["cheapest (no margin)", plain["t_review"], plain["t_block"], plain["total_cost"], plain["fraud_allowed"],
             fmt(plain["legit_reviewed_pct"], "pct"), plain["legit_blocked"]]]
    rows += [[name, b["t_review"], b["t_block"], b["total_cost"], b["fraud_allowed"], fmt(b["legit_reviewed_pct"], "pct"),
              b["legit_blocked"]] for name, b in payload["baselines"].items()]
    check = [[model, method, r["total_cost"], r["fraud_allowed"], fmt(r["legit_reviewed_pct"], "pct"), r["legit_blocked"],
              r["check_day_frauds_given_zero"]]
             for model, by in payload["check_day_test"].items() if model != "note" for method, r in by.items()]
    body = [
        f"Model: **{payload['proposed_model']}**. Calibration: **{calibration['method']}**"
        + (f" (isotonic rejected: {calibration['isotonic_rejected_because']})" if calibration.get("isotonic_rejected_because") else "")
        + f". Threshold rule: {payload['threshold_rule']}.",
        table(["operating point", "review ≥", "block ≥", "cost", "fraud let through", "legit reviewed", "wrongful blocks"],
              rows, ["auto", "threshold", "threshold", "money", "int", "auto", "int"]),
        "These costs are in sample: the thresholds were chosen on the same days.",
        "## Distance to the cost cliff",
        (f"The lowest-scoring fraud that is still caught has probability {cliff['cliff']:.6g}. Every score could shrink by "
         f"**×{cliff['odds_factor_to_cliff']:.2f}** (in odds) before it slipped under the review threshold; just past that "
         f"point the cost is {fmt(cliff['cost_just_past_cliff'], 'money')} instead of {fmt(cliff['cost_at_threshold'], 'money')}."
         if cliff and cliff.get("odds_factor_to_cliff") else "No fraud is caught, so there is no cliff to measure."),
        f"## Out of sample: fitted on the other days, cost on {days_text(ctx.config.check_days)}",
        table(["model", "calibration", "cost", "fraud let through", "legit reviewed", "wrongful blocks", "frauds given 0"],
              check, ["auto", "auto", "money", "int", "auto", "int", "int"]),
    ]
    ctx.write_report(TITLE, "\n\n".join(body))
