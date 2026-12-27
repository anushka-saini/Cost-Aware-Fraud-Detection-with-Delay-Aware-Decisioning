"""02 Split protocol: which days train, tune, calibrate and test?

The periods come from the config and must be in time order without overlap
(checked when the config loads). This stage counts rows and fraud in each
period from the audit's daily table and then *freezes* the protocol:
``results/<ds>/splits.json`` records the periods, folds, check day, costs and
the final-test rule, with a hash.

Once frozen, the protocol cannot be changed quietly: if the config's periods,
costs or final-test rule differ from the frozen file, this stage (and stages
05-07) stop. That is what makes "the split and the rule were fixed before any
modelling" checkable.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from fraud.pipeline.config import PERIODS
from fraud.pipeline.report import days_text, fmt, table
from fraud.registry import git_hash

TITLE = "Split protocol"
QUESTION = "Which days train, tune, calibrate and test?"
SECTIONS = ["periods", "folds", "check_day", "check_days", "costs", "final_test"]
UPSTREAM = ["audit"]
PROTECTED = ("periods", "folds", "check_day", "check_days", "costs", "final_test")


def files(ctx):
    return []


def protocol(config) -> dict:
    return {k: config.get(k) for k in PROTECTED}


def frozen_path(ctx):
    return ctx.results_dir / "splits.json"


def check_frozen(ctx) -> dict:
    """The frozen protocol; stops if the config no longer matches it."""
    path = frozen_path(ctx)
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run stage 02 first, so the split and the final-test rule are "
                         "fixed before any model is trained")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["protocol_hash"] != ctx.config.hash(*PROTECTED):
        raise SystemExit(f"configs/{ctx.dataset}.yaml no longer matches the protocol frozen in {path} "
                         f"(periods, folds, check day, costs or final-test rule changed). Changing them after "
                         "they were fixed is not allowed; see docs/ANALYSIS_METHOD.md.")
    return frozen


def run(ctx, refreeze: bool = False):
    config = ctx.config
    if config.get("protocol_status", "approved") != "approved":
        raise SystemExit(f"The protocol in configs/{ctx.dataset}.yaml is marked protocol_status: "
                         f"{config['protocol_status']}. Check its periods, folds, check days, costs and final-test rule "
                         "against reports/" + ctx.dataset + "/01_audit.md, set protocol_status: approved, then rerun. "
                         "Nothing has been frozen and no model has seen the test period.")
    daily = {r["day"]: r for r in ctx.section("audit")["daily"]}
    periods = []
    for period in PERIODS:
        days = config.days(period)
        absent = [d for d in days if d not in daily]
        if absent:
            raise SystemExit(f"{period}: days {absent} have no transactions")
        n = sum(daily[d]["n"] for d in days)
        fraud = sum(daily[d]["n_fraud"] for d in days)
        periods.append({"period": period, "legacy_name": config.legacy_name(period), "days": days,
                        "n_rows": n, "n_fraud": fraud, "fraud_rate": fraud / n})
    payload = {"periods": periods, "folds": [{"train": t, "validate": v} for t, v in config.folds],
               "check_days": config.check_days, "costs": config["costs"],
               "final_test_rule": config["final_test"]["rule"]}

    path = frozen_path(ctx)
    status, write = "frozen now", True
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        tested = (ctx.results_dir / "final_test.json").exists()
        if old["protocol_hash"] == config.hash(*PROTECTED):
            status, write = f"already frozen on {old['frozen_at']}, unchanged", False
        elif refreeze and not tested:
            status = "re-frozen (the final test has not run)"
        else:
            raise SystemExit(f"The protocol in configs/{ctx.dataset}.yaml differs from the one frozen in {path}. "
                             "It cannot change after it is fixed"
                             + (" (the final test has already run)." if tested
                                else "; pass --refreeze if no model has been trained on it yet."))
    if write:
        path.write_text(json.dumps({"dataset": ctx.dataset, "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
                                    "git_hash": git_hash(), "protocol_hash": config.hash(*PROTECTED),
                                    "protocol": protocol(config), "counts": periods}, indent=2), encoding="utf-8")
    # The freeze time, not the status text: it only changes when the protocol is re-frozen,
    # so rerunning this stage does not make every later stage look out of date.
    payload["frozen_at"] = json.loads(path.read_text(encoding="utf-8"))["frozen_at"]
    ctx.record("splits", payload)

    rows = [[p["period"], p["legacy_name"], days_text(p["days"]), p["n_rows"], p["n_fraud"], fmt(p["fraud_rate"], "pct")]
            for p in periods]
    roles = {"train": "fit the models", "tune": "choose hyperparameters (inside the folds)",
             "calibrate": "calibration, thresholds, choosing between models",
             "test": "the one-time final test"}
    body = [
        "## Periods", table(["period", "earlier name", "days", "rows", "fraud", "fraud rate"], rows),
        "\n".join(f"- **{p}**: {r}" for p, r in roles.items()),
        "## Hyperparameter folds",
        table(["fold", "train on", "validate on"], [[i + 1, days_text(t), days_text(v)] for i, (t, v) in enumerate(config.folds)]),
        f"Check days inside the calibration period: **{days_text(config.check_days)}** (calibration and thresholds fitted on the "
        "period's earlier days are measured on it, out of sample).",
        "## Final-test rule (fixed now, before any model is trained)", f"> {config['final_test']['rule']}",
        f"Protocol status: **{status}** (`results/{ctx.dataset}/splits.json`).",
    ]
    ctx.write_report(TITLE, "\n\n".join(body))

    checks = {}
    if config.frozen:
        record = ctx.legacy_record()
        by = {p["period"]: p for p in periods}
        held = record["v3_held_out"]
        rule0 = record["rule_baselines"]["rules"][0]
        checks = {
            "test_rows_match_v3_held_out": (by["test"]["n_rows"], by["test"]["n_fraud"]) == (held["n_rows"], held["n_fraud"]),
            "calibrate_rows_match_rule_baselines": (by["calibrate"]["n_rows"], by["calibrate"]["n_fraud"])
            == (rule0["days_11_13"]["n_rows"], rule0["days_11_13"]["n_fraud"]),
            "design_rows_match_rule_baselines": (by["train"]["n_rows"] + by["tune"]["n_rows"],
                                                 by["train"]["n_fraud"] + by["tune"]["n_fraud"])
            == (rule0["design_days"]["n_rows"], rule0["design_days"]["n_fraud"]),
        }
        ctx.record("reproduction_02", {"split_checks": {**checks, "passed": all(checks.values())}})
    return {"periods": {p["period"]: (p["n_rows"], p["n_fraud"]) for p in periods}, "status": status, "checks": checks}
