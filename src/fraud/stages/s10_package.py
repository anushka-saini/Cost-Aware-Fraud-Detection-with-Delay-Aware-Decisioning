"""10 Packaging: the model bundle and its model card.

Research mode: the approved model (proposed family, all seeds, stage 06's
calibrator and thresholds, the feature list and the encoders) is registered
as ``models/registry/<name>/<dataset>/<version>`` only if the final test
said it replaces the incumbent, and a model card is written from the
recorded numbers. Otherwise nothing is registered and the card says why.

Frozen mode (PaySim): model v3 is already registered (``fraud_scorer/v3``). The
stage checks that the bundle the API serves is exactly the model the
pipeline reproduced: same seeds' scores, same calibrator, same thresholds,
same inputs, and the metrics stored in it equal the record's.
"""

from __future__ import annotations

import json

import joblib
import numpy as np

from fraud.pipeline.config import display_path
from fraud.pipeline.dataset import load_frame, xy
from fraud.pipeline.report import ci, days_text, fmt, table
from fraud.pipeline.scoring import approved_bundle

TITLE = "Packaging"
QUESTION = "Model bundle + model card"
SECTIONS = ["package", "frozen", "periods", "costs"]
UPSTREAM = ["decisions", "final_test", "final_test_reproduction", "explanations"]
POINT_KEYS = ("total_cost", "fraud_allowed", "legit_reviewed_pct", "legit_blocked", "block_precision", "block_recall",
              "block_f1")


def files(ctx):
    return [ctx.runs_dir / "decision.joblib"]


def verify_frozen(ctx) -> dict:
    from fraud.models import predict_fraud_proba
    config = ctx.config
    bundle = approved_bundle(ctx)
    decision = joblib.load(ctx.runs_dir / "decision.joblib")
    run = joblib.load(config.resolve(f"{config['frozen']['runs']}/{decision['model']}.joblib"))
    frame = load_frame(config, run["features"], ["calibrate"])
    X, _ = xy(frame, config, config.days("calibrate"), run["features"])
    bundle_models = bundle["model"] if isinstance(bundle["model"], list) else [bundle["model"]]
    run_models = [run["models"][s] for s in sorted(run["models"])]
    score_diff = max(float(np.max(np.abs(predict_fraud_proba(a, X) - predict_fraud_proba(b, X))))
                     for a, b in zip(bundle_models, run_models, strict=True))
    probe = np.geomspace(1e-9, 1 - 1e-9, 200)
    record = ctx.legacy_record()
    held = record["final_test"]
    expected_metrics = {
        "eval_2_pr_auc": record["model_comparison"]["leaderboard"][decision["model"]]["pr_auc"]["pr_auc"],
        "eval_2_total_cost": record["calibration_and_thresholds"]["safe_point"]["total_cost"],
        "held_out": {k: held["v3"]["pr_auc"][k] for k in ("pr_auc", "ci_low", "ci_high")}
        | {k: held["v3"]["operating_point"][k] for k in POINT_KEYS},
    }
    check = {
        "bundle": f"{bundle['name']} {bundle['version']}",
        "n_models": len(bundle_models), "n_seeds_in_run": len(run_models),
        "max_score_difference_on_calibration_rows": score_diff,
        "calibrator_max_difference": float(np.max(np.abs(bundle["calibrator"].transform(probe)
                                                         - decision["calibrator"].transform(probe)))),
        "thresholds_same": bundle["thresholds"] == decision["thresholds"],
        "features_same": list(bundle["feature_columns"]) == list(run["features"]),
        "stored_metrics_match_record": bundle["metrics"] == expected_metrics,
    }
    check["passed"] = (len(bundle_models) == len(run_models) and score_diff <= 1e-12
                       and check["calibrator_max_difference"] <= 1e-6 and check["thresholds_same"]
                       and check["features_same"] and check["stored_metrics_match_record"])
    return check


def register(ctx) -> dict:
    from fraud.registry import save_bundle
    config = ctx.config
    final = ctx.section("final_test")
    if not final["replace_incumbent"]:
        return {"registered": False, "reason": final["verdict"]}
    bundle = approved_bundle(ctx)
    decisions = ctx.section("decisions")
    encoders = json.loads((ctx.runs_dir / "encoders.json").read_text(encoding="utf-8")) \
        if (ctx.runs_dir / "encoders.json").exists() else None
    metrics = {"calibrate_total_cost": decisions["safe_point"]["total_cost"],
               "test": {k: final["challenger"]["pr_auc"][k] for k in ("pr_auc", "ci_low", "ci_high")}
               | {k: final["challenger"]["operating_point"][k] for k in POINT_KEYS}}
    target = save_bundle(config["package"]["registry_name"], dataset=config.name, model=bundle["model"],
                         feature_columns=bundle["feature_columns"], calibrator=bundle["calibrator"],
                         thresholds=bundle["thresholds"], metrics=metrics, train_days=config.days("train"),
                         protocol={"family": bundle["family"], "hyperparameters": bundle["params"],
                                   "seeds": config.final_seeds, "chosen_on": "folds inside train + tune",
                                   "calibration_and_thresholds_chosen_on": days_text(config.days("calibrate")),
                                   "final_test": f"{days_text(config.days('test'))}, run once"},
                         extra={"encoders": encoders})
    return {"registered": True, "path": display_path(target)}


def model_card(ctx, packaged: dict) -> str:
    config = ctx.config
    metrics = ctx.metrics()
    final = metrics.get("final_test_reproduction" if config.frozen else "final_test")
    decisions, audit = metrics["decisions"], metrics["audit"]
    explanations = metrics.get("explanations", {})
    challenger = final["challenger"]
    p = challenger["operating_point"]
    top = [r["feature"] for r in explanations.get("importance", {}).get("features", [])[:5]]
    splits = {s["period"]: s for s in metrics["splits"]["periods"]}
    lines = [
        f"# Model card: {config.title}",
        f"*Written by `{ctx.source}` from `results/{ctx.dataset}/metrics.json`.*",
        "## Model",
        f"- Family: **{challenger['model']}**, {len(config.final_seeds)} seeds averaged; calibration: {challenger['calibration']}.",
        f"- Thresholds: review at probability ≥ {decisions['safe_point']['t_review']:.6g}, block at ≥ "
        f"{decisions['safe_point']['t_block']:.6g} (lowest worst-case cost if calibrated odds are off by up to "
        f"×{config['decisions']['odds_margin']:g}).",
        "- Registry: " + (packaged.get("check", {}).get("bundle") or packaged.get("path")
                          or f"not registered ({packaged.get('reason')})"),
        "## Data",
        f"- {audit['n_rows']:,} transactions, {audit['n_fraud']:,} fraud ({fmt(audit['fraud_rate'], 'pct')}); adapter "
        f"`{audit['adapter']}`. Licence: {audit['licence']}.",
        "- Periods: " + "; ".join(f"{k} {days_text(v['days'])} ({v['n_rows']:,} rows, {v['n_fraud']:,} fraud)"
                                  for k, v in splits.items()) + ".",
        "## Results on the test period (run once)",
        table(["measure", "value"], [["PR-AUC [95% CI]", ci(challenger["pr_auc"], "pr_auc")],
                                     ["ROC-AUC [95% CI]", ci(challenger["roc_auc"], "roc_auc")],
                                     ["total cost", fmt(p["total_cost"], "money")], ["fraud let through", p["fraud_allowed"]],
                                     ["legitimate sent to review", fmt(p["legit_reviewed_pct"], "pct")],
                                     ["wrongful blocks", p["legit_blocked"]]]),
        f"Verdict under the pre-written rule: {final['verdict']}",
        "## What it relies on",
        ("Largest average contributions on fraud: " + ", ".join(top) + ".") if top else "Not measured (not a tree model).",
        "## Costs",
        f"A missed fraud costs its amount, a wrongful block {config.cost_false_block:g}, a review {config.cost_review:g}. "
        "These are illustrative, not real business costs.",
        "## Limitations",
        "- See the robustness report (stage 08) for drift and the stress test; the review threshold's distance to the "
        "cost cliff is in stage 06.",
    ]
    if config.frozen:
        lines.append("- PaySim is a simulator; the strongest inputs read its balance bookkeeping. See `docs/MODEL_CARD.md` "
                     "for the full model v3 card.")
    return "\n\n".join(lines) + "\n"


def run(ctx):
    config = ctx.config
    if config.frozen:
        packaged = {"check": verify_frozen(ctx)}
        ctx.record("reproduction_10", {"registered_bundle": packaged["check"]})
        out = {"reproduction": {"registered_bundle": packaged["check"]["passed"]}}
    else:
        packaged = register(ctx)
        out = packaged
    ctx.record("package", packaged)
    (ctx.reports_dir / "MODEL_CARD.md").write_text(model_card(ctx, packaged), encoding="utf-8")
    body = ["The model card is in [MODEL_CARD.md](MODEL_CARD.md)."]
    if config.frozen:
        c = packaged["check"]
        body.append(table(["check", "result"], [["bundle", c["bundle"]], ["models in bundle / seeds in run", f"{c['n_models']} / {c['n_seeds_in_run']}"],
                                                ["largest score difference", f"{c['max_score_difference_on_calibration_rows']:.3g}"],
                                                ["calibrator difference", f"{c['calibrator_max_difference']:.3g}"],
                                                ["thresholds same", c["thresholds_same"]], ["inputs same", c["features_same"]],
                                                ["stored metrics match the record", c["stored_metrics_match_record"]],
                                                ["passed", c["passed"]]]))
    else:
        body.append(f"Registered: **{fmt(packaged['registered'])}**" + (f" at `{packaged['path']}`." if packaged.get("path")
                                                                         else f". {packaged.get('reason', '')}"))
    ctx.write_report(TITLE, "\n\n".join(body))
    return out
