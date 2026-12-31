"""07 Final test: one time, under a rule written before the test.

The rule is ``final_test`` in the config, frozen in stage 02's
``results/<ds>/splits.json``; this stage stops if the two differ. It scores
the test period once with exactly what stage 06 approved (the proposed
model's seeds, its calibrator, its thresholds), scores the incumbent the same
way (another model, or the best hand-written rule from stage 04), tests each
condition with a paired bootstrap, and writes ``results/<ds>/final_test.json``.
If that file exists the stage refuses to run: nothing is tuned or tried
again after the test.

Frozen mode (PaySim): model v3's held-out test already ran on 6 Nov 2026 and is
never run again. The stage rebuilds the same numbers from model v3's saved models
and stage 06's (reproduced) calibrator and checks them against the record.
It writes no final-test file and changes nothing in the record.
"""

from __future__ import annotations

import json

import joblib
import numpy as np

from fraud.evaluation import (
    cost_report,
    paired_bootstrap_difference,
    paired_cost_difference,
    pr_auc_with_ci,
    roc_auc_with_ci,
    row_costs,
)
from fraud.models import predict_fraud_proba
from fraud.pipeline.dataset import feature_columns, load_frame, xy
from fraud.pipeline.decisions import ALLOW_ALL, POINT_KEYS, REVIEW_ALL
from fraud.pipeline.report import ci, diff_ci, fmt, table
from fraud.rules import STAND_IN_PROBABILITY, STAND_IN_THRESHOLDS, describe
from fraud.stages.s02_splits import check_frozen
from fraud.stages.s04_baselines import rule_frame, rule_set

TITLE = "Final test"
QUESTION = "One-time test under a pre-written rule"
SECTIONS = ["final_test", "periods", "costs", "statistics", "rules", "frozen"]
UPSTREAM = ["leaderboard", "decisions", "baselines"]
HELD_OUT_ALIASES = {"v3": "challenger", "v2_deployed": "incumbent", "v3_minus_v2": "challenger_minus_incumbent",
                    "deploy_v3": "replace_incumbent"}
RULE_ALIASES = {"days_11_13": "calibrate", "days_14_16": "test", "v3": "model_reference"}


def files(ctx):
    return [ctx.runs_dir / "decision.joblib"]


def result_path(ctx):
    return ctx.results_dir / "final_test.json"


def ensemble(models: dict, X) -> np.ndarray:
    return np.mean([predict_fraud_proba(m, X) for m in models.values()], axis=0)


def scored(y, raw, probs, amounts, t_review, t_block) -> dict:
    point = cost_report(y, probs, amounts, t_review, t_block)
    return {"pr_auc": pr_auc_with_ci(y, raw), "roc_auc": roc_auc_with_ci(y, raw),
            "operating_point": {k: point[k] for k in POINT_KEYS}}


def review_cost_sensitivity(review_costs, y, amounts, challenger, incumbent) -> list[dict]:
    """Total costs of both sides at their approved thresholds, priced with other review costs.

    ``challenger`` and ``incumbent`` are (probabilities, thresholds). The
    thresholds are not chosen again: this shows how the verdict depends on the
    price of a review, not what the best policy would be at that price.
    """
    rows = []
    for review_cost in review_costs:
        sides = [row_costs(y, probs, amounts, t["t_review"], t["t_block"], cost_review=float(review_cost))
                 for probs, t in (challenger, incumbent)]
        rows.append({"review_cost": float(review_cost), "challenger_total_cost": float(sides[0].sum()),
                     "incumbent_total_cost": float(sides[1].sum()),
                     "challenger_minus_incumbent": paired_cost_difference(sides[0], sides[1])})
    return rows


def evaluate_conditions(conditions, tests) -> tuple[dict, bool]:
    results, ok = {}, True
    for c in conditions:
        test = tests[c["metric"]]
        higher = bool(test["significant"] and test["difference"] > 0)
        if c["require"] == "significantly_higher":
            passed = higher
        elif c["require"] == "not_significantly_higher":
            passed = not higher
        elif c["require"] == "significantly_lower":
            passed = bool(test["significant"] and test["difference"] < 0)
        else:
            raise ValueError(f"unknown requirement {c['require']!r}")
        results[f"{c['metric']}_{c['require']}"] = passed
        ok &= passed
    return results, ok


def run(ctx):
    config = ctx.config
    spec = config["final_test"]
    if not config.frozen:
        check_frozen(ctx)
        if result_path(ctx).exists():
            raise SystemExit(f"{result_path(ctx)} exists: the final test has been run. It is not run twice.")
    decision = joblib.load(ctx.runs_dir / "decision.joblib")
    proposed = ctx.section("leaderboard")["proposed"]
    if config.frozen:
        challenger_name = spec["challenger"]
        run_file = config.resolve(f"{config['frozen']['runs']}/{challenger_name}.joblib")
    else:
        challenger_name = proposed if spec["challenger"] == "proposed" else spec["challenger"]
        run_file = ctx.runs_dir / f"{challenger_name}.joblib"
    if decision["model"] != challenger_name:
        raise SystemExit(f"stage 06 approved {decision['model']}, but the final test names {challenger_name}")
    run = joblib.load(run_file)

    features = feature_columns(config)
    incumbent_spec = config["frozen"]["incumbent"] if config.frozen else None
    extra = []
    if incumbent_spec:
        from fraud.features import FEATURE_SETS
        extra = FEATURE_SETS[incumbent_spec["features"]]
    columns = list(dict.fromkeys([*run["features"], *features, *extra]))
    frame = load_frame(config, columns, ["test"])
    X, y = xy(frame, config, config.days("test"), columns)
    amounts = frame[config.amount_column].to_numpy()
    ctx.log(f"test period {config.days('test')}: {len(y):,} rows, {int(y.sum())} fraud (scored once)")

    raw_c = ensemble(run["models"], X[run["features"]])
    probs_c = decision["calibrator"].transform(raw_c)
    t_c = decision["thresholds"]
    challenger = {"model": challenger_name, "calibration": decision["calibration"],
                  **scored(y, raw_c, probs_c, amounts, t_c["t_review"], t_c["t_block"])}
    costs_c = row_costs(y, probs_c, amounts, t_c["t_review"], t_c["t_block"])

    # The incumbent: a model (PaySim: model v2 as deployed) or the best rule from stage 04.
    baselines_section = ctx.section("baselines")
    rules = rule_set(config)
    test_rules = rule_frame(config, ["test"])
    assert np.array_equal(test_rules[config.label_column].to_numpy(), y), "rule rows differ from the model rows"
    plan = baselines_section["plan"]
    if incumbent_spec:
        from fraud.registry import load_bundle
        inc_run = joblib.load(config.resolve(incumbent_spec["run"]))
        bundle = load_bundle(*incumbent_spec["bundle"])
        raw_i = ensemble(inc_run["models"], X[extra])
        probs_i = bundle["calibrator"].transform(raw_i)
        t_i = bundle["thresholds"]
        incumbent = scored(y, raw_i, probs_i, amounts, t_i["t_review"], t_i["t_block"])
        incumbent_name = incumbent_spec["name"]
    else:
        incumbent_name = baselines_section["best_rule"] if spec["incumbent"] == "best_rule" else spec["incumbent"]
        tiers = rules.apply(test_rules, plan, incumbent_name)
        raw_i = probs_i = STAND_IN_PROBABILITY[tiers]
        t_i = STAND_IN_THRESHOLDS
        incumbent = {"rule": incumbent_name, **scored(y, raw_i, probs_i, amounts, t_i["t_review"], t_i["t_block"])}
    costs_i = row_costs(y, probs_i, amounts, t_i["t_review"], t_i["t_block"])

    tests = {"pr_auc": paired_bootstrap_difference(y, raw_c, raw_i),
             "roc_auc": paired_bootstrap_difference(y, raw_c, raw_i, metric="roc_auc"),
             "cost": paired_cost_difference(costs_c, costs_i)}
    conditions, replace = evaluate_conditions(spec["conditions"], tests)
    verdict = (f"{challenger_name} meets the rule: it replaces {incumbent_name}." if replace
               else f"{challenger_name} does not meet the rule: {incumbent_name} stays.")
    payload = {
        "days": config.days("test"), "n_rows": int(len(y)), "n_fraud": int(y.sum()), "decision_rule": spec["rule"],
        "challenger": challenger, "incumbent": incumbent, "incumbent_name": incumbent_name,
        "challenger_minus_incumbent": tests,
        "baselines": {"block_nothing": {k: v for k, v in cost_report(y, probs_c, amounts, *ALLOW_ALL).items() if k in POINT_KEYS},
                      "review_everything": {k: v for k, v in cost_report(y, probs_c, amounts, *REVIEW_ALL).items()
                                            if k in POINT_KEYS}},
        "conditions": conditions,
        "pr_auc_significantly_higher": bool(tests["pr_auc"]["significant"] and tests["pr_auc"]["difference"] > 0),
        "cost_significantly_higher": bool(tests["cost"]["significant"] and tests["cost"]["difference"] > 0),
        "replace_incumbent": replace, "verdict": verdict,
    }

    # Every rule on the test period, next to the model.
    counts = {"calibrate": None, "test": {"n_rows": int(len(y)), "n_fraud": int(y.sum())}}
    cal = baselines_section["rules"][0]["calibrate"]
    counts["calibrate"] = {"n_rows": cal["n_rows"], "n_fraud": cal["n_fraud"]}
    rules_payload = {
        "design_days": baselines_section["design_days"],
        "scored_days": {"calibrate": config.days("calibrate"), "test": config.days("test")},
        "cut_off_search": baselines_section["cut_off_search"], "costs": baselines_section["costs"],
        "rules": [{**r, "test": rules.report(test_rules, rules.apply(test_rules, plan, r["key"]))}
                  for r in baselines_section["rules"]],
        "best_rule": baselines_section["best_rule"],
        "model_reference": {"calibrate": describe(ctx.section("decisions")["safe_point"], **counts["calibrate"]),
                            "test": describe(challenger["operating_point"], **counts["test"])},
    }
    payload["rules_on_test"] = rules_payload
    if spec.get("report_review_costs"):
        payload["review_cost_sensitivity"] = {
            "thresholds": "as approved in stage 06; the verdict uses the configured review cost",
            "rows": review_cost_sensitivity(spec["report_review_costs"], y, amounts, (probs_c, t_c), (probs_i, t_i)),
        }

    out = {"verdict": verdict}
    if config.frozen:
        from fraud.pipeline.reproduce import compare
        record = ctx.legacy_record()
        reproduction = {"final_test": compare(record["final_test"], payload, aliases=HELD_OUT_ALIASES),
                        "rule_baselines": compare(record["rule_baselines"], rules_payload, aliases=RULE_ALIASES)}
        ctx.record("final_test_reproduction", payload)
        ctx.record("reproduction_07", reproduction)
        out["reproduction"] = {k: v["passed"] for k, v in reproduction.items()}
    else:
        ctx.record("final_test", payload)
        result_path(ctx).write_text(json.dumps({"ran_at": ctx.metrics()["final_test"]["_generated_at"],
                                                "verdict": verdict, "replace_incumbent": replace}, indent=2), encoding="utf-8")
    write_report(ctx, payload)
    return out


def write_report(ctx, payload):
    c, i = payload["challenger"], payload["incumbent"]
    t = payload["challenger_minus_incumbent"]
    name_i = payload["incumbent_name"]

    def point_row(label, block):
        p = block["operating_point"]
        return [label, ci(block["pr_auc"], "pr_auc"), ci(block["roc_auc"], "roc_auc"), p["total_cost"], p["fraud_allowed"],
                fmt(p["legit_reviewed_pct"], "pct"), p["legit_blocked"]]
    rows = [point_row(f"{c['model']} (challenger)", c), point_row(f"{name_i} (incumbent)", i)]
    rule_rows = [[r["key"], r["tier"], r["test"]["total_cost"], r["test"]["fraud_allowed"], fmt(r["test"]["recall"], "pct"),
                  fmt(r["test"]["review_rate"], "pct"), fmt(r["test"]["block_rate"], "pct")] for r in payload["rules_on_test"]["rules"]]
    m = payload["rules_on_test"]["model_reference"]["test"]
    rule_rows.append([c["model"], "model", m["total_cost"], m["fraud_allowed"], fmt(m["recall"], "pct"),
                      fmt(m["review_rate"], "pct"), fmt(m["block_rate"], "pct")])
    frozen_note = ("\n\n*PaySim: this is model v3's one-time held-out test (run once, 6 Nov 2026), rebuilt from the saved models to "
                   "check the pipeline reproduces it. It was not run again as a test and nothing was chosen from it.*"
                   if ctx.config.frozen else "")
    body = [
        f"Test period: {payload['n_rows']:,} rows, {payload['n_fraud']:,} fraud.{frozen_note}",
        "## The rule (written before the test)", f"> {payload['decision_rule']}",
        "## Result",
        table(["", "PR-AUC [95% CI]", "ROC-AUC [95% CI]", "cost", "fraud let through", "legit reviewed", "wrongful blocks"],
              rows, ["auto", "auto", "auto", "money", "int", "auto", "int"]),
        f"- PR-AUC difference: {diff_ci(t['pr_auc'])}\n- Cost difference: {diff_ci(t['cost'], 'money')}",
        "Conditions: " + ", ".join(f"{k} **{'met' if v else 'not met'}**" for k, v in payload["conditions"].items()) + ".",
        f"**{payload['verdict']}**",
        "## Rules on the test period", table(["rule", "tier", "cost", "fraud let through", "recall", "review rate", "block rate"],
                                            rule_rows, ["auto", "auto", "money", "int", "auto", "auto", "auto"]),
        f"For scale: blocking nothing would cost {fmt(payload['baselines']['block_nothing']['total_cost'], 'money')}; "
        f"reviewing everything {fmt(payload['baselines']['review_everything']['total_cost'], 'money')}.",
    ]
    sensitivity = payload.get("review_cost_sensitivity")
    if sensitivity:
        cost_rows = [[r["review_cost"], r["challenger_total_cost"], r["incumbent_total_cost"],
                      diff_ci(r["challenger_minus_incumbent"], "money")] for r in sensitivity["rows"]]
        body += ["## Other review costs",
                 "The same thresholds and transactions, with a review priced differently. The verdict above uses the "
                 "configured review cost; these rows do not change it.",
                 table(["review cost", "model cost", "rule cost", "model minus rule [95% CI]"], cost_rows,
                       ["money", "money", "money", "auto"])]
    ctx.write_report(TITLE, "\n\n".join(body))
