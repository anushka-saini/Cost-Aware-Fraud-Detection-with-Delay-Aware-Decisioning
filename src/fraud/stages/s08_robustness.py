"""08 Robustness: drift, stress tests, ablations, label delay.

* **Drift**: PSI of every input and of the model score, each later period
  against the training period, plus the review and block rates against the
  band expected from the calibration period (``fraud.monitoring``, the same
  code the monitoring job and the API use).
* **Stress test**: shift the inputs the model relies on and rescore, to see
  how many frauds slip through and whether monitoring would raise an alert.
* **Ablation** (research mode): refit the reference model without one
  feature group at a time; PR-AUC on the calibration period, paired test.
* **Label delay** (research mode): refit as if the last D days of training
  labels had not arrived yet; PR-AUC on the calibration period.

Everything here describes the approved model; nothing is chosen from it.

Frozen mode (PaySim): drift and the stress test are rebuilt for model v3 and
checked against the record's ``monitoring``. Model v3 is not retrained, so
the ablation and label-delay results are the model v2 study's recorded ones,
reported as they are.
"""

from __future__ import annotations

import numpy as np

from fraud.evaluation import cost_report, paired_bootstrap_difference, pr_auc
from fraud.monitoring import build_report, novelty_share
from fraud.pipeline.dataset import feature_columns, load_frame, xy
from fraud.pipeline.report import days_text, fmt, table
from fraud.pipeline.scoring import approved_scorer
from fraud.stages.s02_splits import check_frozen

TITLE = "Robustness"
QUESTION = "Drift, stress tests, ablations, label delay"
SECTIONS = ["robustness", "periods", "statistics", "package", "models"]
UPSTREAM = ["decisions", "final_test", "final_test_reproduction"]
ALIASES = {"eval_1": "tune", "eval_2": "calibrate", "held_out": "test", "share_of_zero_values_held_out": "share_of_zero_values_test"}


def files(ctx):
    return []


def tier_rates(scored):
    return float((scored["tier"] == "REVIEW").mean()), float((scored["tier"] == "BLOCK").mean())


def drift_and_stress(ctx, scorer):
    config = ctx.config
    spec = config["robustness"]
    columns = scorer.base_columns
    novelty = None
    if spec.get("novelty_detector"):
        from fraud.registry import load_bundle
        novelty = load_bundle(*spec["novelty_detector"])
    novelty_columns = novelty["feature_columns"] if novelty else []
    frame = load_frame(config, list(dict.fromkeys([*columns, *novelty_columns])))
    limits = {"psi_warning": float(spec["psi_warning"]), "psi_alert": float(spec["psi_alert"]),
              "rate_band": tuple(spec["rate_band"])}
    ref_period = spec["reference_period"]
    reference_name = f"{config.legacy_name(ref_period) if config.frozen else ref_period} ({days_text(config.days(ref_period))})"

    X_ref, _ = xy(frame, config, config.days(ref_period), columns)
    ref = scorer.score_frame(X_ref)
    reference_scores = {"model_score": ref["fraud_probability"].to_numpy()}
    scored = {p: scorer.score_frame(xy(frame, config, config.days(p), columns)[0]) for p in spec["periods"]}
    expected_review, expected_block = tier_rates(scored["calibrate"])
    novelty_by_period = {}
    if novelty:
        for p in spec["periods"]:
            Xn, _ = xy(frame, config, config.days(p), novelty_columns)
            novelty_by_period[p] = novelty_share(novelty["model"].anomaly_score(Xn), novelty["thresholds"]["novelty"])

    reports = {}
    for p in spec["periods"]:
        X, _ = xy(frame, config, config.days(p), columns)
        review_rate, block_rate = tier_rates(scored[p])
        reports[p] = build_report(
            period=p, days=config.days(p), reference=X_ref, current=X, feature_columns=columns,
            reference_scores=reference_scores, current_scores={"model_score": scored[p]["fraud_probability"].to_numpy()},
            review_rate=review_rate, expected_review_rate=expected_review, block_rate=block_rate,
            expected_block_rate=expected_block, novelty=novelty_by_period.get(p),
            expected_novelty=novelty["metrics"]["expected_novelty_share"] if novelty else None,
            model={"name": scorer.name, "version": scorer.version}, reference_name=reference_name, **limits)
        ctx.log(f"{p}: status {reports[p]['status']}; review rate {review_rate:.4f}, block rate {block_rate:.5f}")

    stress = spec.get("stress")
    stress_out = None
    if stress:
        X_s, y_s = xy(frame, config, config.days(stress["period"]), columns)
        amounts = X_s[config.amount_column].to_numpy() if config.amount_column in X_s else \
            frame.loc[X_s.index, config.amount_column].to_numpy()

        def evaluate(X):
            out = scorer.score_frame(X)
            report = cost_report(y_s, out["fraud_probability"].to_numpy(), amounts, scorer.t_review, scorer.t_block)
            return {"pr_auc": pr_auc(y_s, out["raw_score"].to_numpy()),
                    **{k: report[k] for k in ("total_cost", "fraud_allowed", "legit_reviewed_pct", "legit_blocked", "block_recall")}}

        baseline = evaluate(X_s)
        scenarios = []
        for kind, values in (("multiply", stress.get("multiply", [])), ("add", stress.get("add", []))):
            for value in values:
                shifted = X_s.copy()
                for f in stress["features"]:
                    shifted[f] = shifted[f] * value if kind == "multiply" else shifted[f] + value
                result = evaluate(shifted)
                psi_rows = build_report(period="stress", days=[], reference=X_ref, current=shifted,
                                        feature_columns=stress["features"], reference_scores={}, current_scores={},
                                        **limits)["psi"]
                scenarios.append({"kind": kind, "value": value, **result, "psi": {r["name"]: r["psi"] for r in psi_rows},
                                  "would_alert": any(r["level"] == "alert" for r in psi_rows)})
                ctx.log(f"  stress {kind} {value}: fraud allowed {result['fraud_allowed']}, PSI alert {scenarios[-1]['would_alert']}")
        stress_out = {"split": f"{stress['period']} ({days_text(config.days(stress['period']))})",
                      "features_shifted": stress["features"], "baseline": baseline, "scenarios": scenarios}
        zero = {f: float(np.mean(X_s[f] == 0)) for f in stress["features"]}
    payload = {
        "model": {"name": scorer.name, "version": scorer.version},
        "alert_rules": {"psi_alert_above": limits["psi_alert"], "psi_warning_from": limits["psi_warning"],
                        "review_and_block_rate_band": f"{limits['rate_band'][0]:g}x to {limits['rate_band'][1]:g}x the rate "
                                                      "observed on the calibration period"},
        "reports": reports,
        "novelty": ({"detector": f"novelty_detector {novelty['version']}", "threshold": novelty["thresholds"]["novelty"],
                     "expected_share": novelty["metrics"]["expected_novelty_share"], "share_by_period": novelty_by_period}
                    if novelty else None),
        "stress_test": stress_out,
    }
    if stress:
        payload[f"share_of_zero_values_{stress['period']}"] = zero
    return payload


def ablation_and_delay(ctx):
    """Research mode only: refits of the reference family (calibration period scores)."""
    import joblib

    from fraud.generic_features import feature_groups
    from fraud.tuning import fit_model

    config = ctx.config
    spec = config["robustness"]
    models = config["models"]
    reference = models["reference"]
    run = joblib.load(ctx.runs_dir / f"{reference}.joblib")
    features = feature_columns(config)
    frame = load_frame(config, features, ["train", "tune", "calibrate"])
    X_val, y_val = xy(frame, config, config.days("calibrate"), features)
    seeds = spec.get("refit_seeds", config.final_seeds[:1])
    shares = models.get("net_legit_share", {})

    def fit_and_score(cols, days):
        X, y = xy(frame, config, days, cols)
        return np.mean([predict(fit_model(reference, run["params"], s, X, y, net_legit_share=shares), X_val[cols])
                        for s in seeds], axis=0)

    from fraud.models import predict_fraud_proba as predict
    full = fit_and_score(features, config.days("train"))
    out = {"reference": reference, "seeds": seeds, "full_pr_auc": pr_auc(y_val, full), "ablation": [], "label_delay": []}
    groups = feature_groups(features)
    for group in sorted(set(groups.values())):
        cols = [c for c in features if groups[c] != group]
        if not cols or len(cols) == len(features):
            continue
        scores = fit_and_score(cols, config.days("train"))
        test = paired_bootstrap_difference(y_val, scores, full)
        out["ablation"].append({"without": group, "n_features_removed": len(features) - len(cols),
                                "pr_auc": pr_auc(y_val, scores), "minus_full": test})
        ctx.log(f"  without {group}: PR-AUC {out['ablation'][-1]['pr_auc']:.4f}")
    train_days = config.days("train")
    for delay in spec.get("label_delay_days", []):
        days = train_days[:len(train_days) - delay] if delay else train_days
        if not days:
            continue
        scores = fit_and_score(features, days)
        out["label_delay"].append({"delay_days": delay, "trained_on_days": days, "pr_auc": pr_auc(y_val, scores),
                                   "minus_no_delay": paired_bootstrap_difference(y_val, scores, full)})
    return out


def run(ctx):
    config = ctx.config
    if not config.frozen:
        check_frozen(ctx)
    scorer = approved_scorer(ctx)
    payload = drift_and_stress(ctx, scorer)
    out = {}
    if config.frozen:
        from fraud.pipeline.reproduce import compare
        record = ctx.legacy_record()
        payload["recorded_studies"] = {
            "ablation": {"section": config["robustness"]["recorded_ablation"],
                         "result": record[config["robustness"]["recorded_ablation"]]},
            "label_delay": {"section": config["robustness"]["recorded_label_delay"],
                            "result": record[config["robustness"]["recorded_label_delay"]]},
            "note": "from the model v2 study (results/metrics.json); model v3 is frozen, so they are not re-run",
        }
        reproduction = {"monitoring": compare(record["monitoring"], payload, aliases=ALIASES,
                                                     skip_keys={"period", "review_and_block_rate_band", "override_rate_band"})}
        ctx.record("reproduction_08", reproduction)
        out["reproduction"] = {k: v["passed"] for k, v in reproduction.items()}
    elif config["robustness"].get("refits", True):
        payload["refits"] = ablation_and_delay(ctx)
    ctx.record("robustness", payload)
    write_report(ctx, payload)
    return out


def write_report(ctx, payload):
    rows = []
    for period, report in payload["reports"].items():
        top = sorted((r for r in report["psi"] if r["kind"] == "feature"), key=lambda r: -r["psi"])[:3]
        score = next(r for r in report["psi"] if r["name"] == "model_score")
        rates = {r["name"]: r for r in report["rates"]}
        rows.append([period, report["status"], score["psi"], ", ".join(f"{r['name']} {r['psi']:.3f}" for r in top),
                     fmt(rates["review_rate"]["observed"], "pct"), fmt(rates["block_rate"]["observed"], "pct")])
    body = ["## Drift against the training period",
            table(["period", "status", "score PSI", "largest input PSI", "review rate", "block rate"], rows),
            f"PSI above {payload['alert_rules']['psi_alert_above']} raises an alert, from "
            f"{payload['alert_rules']['psi_warning_from']} a warning. Rates alert outside "
            f"{payload['alert_rules']['review_and_block_rate_band']}."]
    if payload.get("novelty"):
        n = payload["novelty"]
        body.append("Novelty share (expected " + fmt(n["expected_share"], "pct") + "): "
                    + ", ".join(f"{p} {fmt(v, 'pct')}" for p, v in n["share_by_period"].items()) + ".")
    s = payload.get("stress_test")
    if s:
        srows = [["none", "", s["baseline"]["pr_auc"], s["baseline"]["total_cost"], s["baseline"]["fraud_allowed"], "–"]]
        srows += [[r["kind"], r["value"], r["pr_auc"], r["total_cost"], r["fraud_allowed"], r["would_alert"]] for r in s["scenarios"]]
        body += ["## Stress test", f"Shifted: {', '.join(s['features_shifted'])}, on {s['split']}.",
                 table(["shift", "by", "PR-AUC", "cost", "fraud let through", "PSI alert"], srows,
                       ["auto", "auto", "auto", "money", "int", "auto"])]
    refits = payload.get("refits")
    if refits:
        arows = [[r["without"], r["n_features_removed"], r["pr_auc"], f"{r['minus_full']['difference']:+.4f}",
                  r["minus_full"]["significant"]] for r in refits["ablation"]]
        body += ["## Ablation (calibration period)", f"Full {refits['reference']}: PR-AUC {refits['full_pr_auc']:.4f}.",
                 table(["without", "inputs removed", "PR-AUC", "difference", "significant"], arows)]
        drows = [[r["delay_days"], days_text(r["trained_on_days"]), r["pr_auc"], f"{r['minus_no_delay']['difference']:+.4f}",
                  r["minus_no_delay"]["significant"]] for r in refits["label_delay"]]
        if drows:
            body += ["## Label delay", table(["labels late by (days)", "trained on", "PR-AUC", "difference", "significant"], drows)]
    if payload.get("recorded_studies"):
        studies = payload["recorded_studies"]
        ablation = studies["ablation"]["result"]
        body += ["## Ablation and label delay",
                 "Model v3 is frozen, so these are not re-run on PaySim. The model v2 study's recorded results "
                 f"(`results/metrics.json`, sections `{studies['ablation']['section']}` and "
                 f"`{studies['label_delay']['section']}`): removing the balance features "
                 f"({', '.join(ablation['removed_features'])}) took held-out PR-AUC from "
                 f"{ablation['with_balance_features']['pr_auc']:.4f} to {ablation['without_balance_features']['pr_auc']:.4f}, "
                 f"with {fmt(ablation['without_balance_features']['legit_reviewed_pct'], 'pct')} of legitimate traffic "
                 f"sent to review. The label-delay study is summarised in `results/rolling_retraining/summary.md`."]
    ctx.write_report(TITLE, "\n\n".join(body))
