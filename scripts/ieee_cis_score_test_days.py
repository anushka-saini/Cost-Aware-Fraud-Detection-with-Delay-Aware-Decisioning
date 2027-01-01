"""Score IEEE-CIS model v2 on days 152-182, once, next to v1 and the best rule.

These days were already used by v1's final test, so this is a second look at
them, not an untouched test. Everything was chosen before: the features, the
settings, the calibrator and the thresholds (scripts/ieee_cis_capped_decisions.py).
The script refuses to run a second time.

Reports, for v1, v2 and the best rule: PR-AUC and ROC-AUC with intervals;
cost, fraud caught, review rate and wrongful blocks under v2's costs at each
review cap and under v1's costs; paired bootstrap differences; known against
new cards, product, amount quartile and device type; PR-AUC by week (the
label-delay check); drift (PSI) of the top features between days 1-121 and
the test days; what the model relies on (SHAP, LightGBM member) and the most
common plain-English reasons for flagged transactions. Then registers
fraud_scorer/ieee_cis/v2 if every registration condition holds.

Writes models/runs/ieee_cis/v2/test_days.npz (scores; not in git), the
section model_v2_test_days of results/ieee_cis/metrics.json and, if the
conditions hold, the registry bundle (not in git or the image).

    python scripts/ieee_cis_score_test_days.py
    python scripts/ieee_cis_score_test_days.py --rehearse   # the same code on days 122-151, writes nothing
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from fraud import capped_thresholds as ct
from fraud.card_model_data import CardModel, load_frame, period_mask, reason_for, runs_dir, v1_features
from fraud.evaluation import (
    cost_report,
    paired_bootstrap_difference,
    paired_cost_difference,
    pr_auc,
    pr_auc_with_ci,
    psi,
    roc_auc_with_ci,
    row_costs,
)
from fraud.models import predict_fraud_proba
from fraud.pipeline.config import load_config
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.pipeline.decisions import POINT_KEYS
from fraud.results import record
from fraud.rules import STAND_IN_PROBABILITY, STAND_IN_THRESHOLDS
from fraud.stages.s04_baselines import rule_frame, rule_set

SOURCE = "scripts/ieee_cis_score_test_days.py"
BOOSTERS = ["lightgbm", "xgboost", "catboost"]
DONE = "test_days_scored.json"
WEEKS = [(152, 158), (159, 165), (166, 172), (173, 182)]


def side(y, raw) -> dict:
    return {"pr_auc": pr_auc_with_ci(y, raw), "roc_auc": roc_auc_with_ci(y, raw)}


GROUP_KEYS = ("n_rows", "n_fraud", "fraud_caught", "fraud_allowed", "recall", "review_rate", "legit_blocked",
              "total_cost")


def drift(reference: np.ndarray, current: np.ndarray) -> dict:
    """PSI on the values present, and the share missing on each side."""
    reference = reference.astype(np.float64)
    current = current.astype(np.float64)
    present_reference = reference[~np.isnan(reference)]
    present_current = current[~np.isnan(current)]
    value = psi(present_reference, present_current) if len(present_reference) and len(present_current) else None
    return {"psi_of_present_values": value, "missing_share_reference": float(np.isnan(reference).mean()),
            "missing_share_test": float(np.isnan(current).mean())}


def groups_report(y, probs, amounts, thresholds, costs, labels: pd.Series) -> list[dict]:
    rows = []
    for group in labels.dropna().unique():
        mask = (labels == group).to_numpy()
        report = ct.cost_report(y[mask], probs[mask], amounts[mask], thresholds["t_review"], thresholds["t_block"],
                                costs)
        rows.append({"group": str(group), **{k: report[k] for k in GROUP_KEYS}})
    return sorted(rows, key=lambda r: -r["n_rows"])


def main():
    rehearse = "--rehearse" in sys.argv[1:]
    config = load_config("ieee_cis")
    runs = runs_dir(config)
    if not rehearse and (runs / DONE).exists():
        raise SystemExit(f"days 152-182 were already scored for v2 ({runs / DONE}); they are scored once")
    with dataset_settings(config):
        run(config, runs, rehearse)


def load_members(runs) -> dict:
    members = {}
    for family in BOOSTERS:
        members[family] = joblib.load(runs / f"{family}.joblib")["models"]
    return members


def run(config, runs, rehearse: bool):
    """Scores the test days; with ``rehearse`` the calibration days instead, and writes nothing."""
    v2 = config["model_v2"]
    period = v2["protocol"]["calibrate"] if rehearse else v2["protocol"]["test"]
    ctx = StageContext(config, "v2", "test days", log=print)
    tuned = json.loads((runs / "tuned_settings.json").read_text(encoding="utf-8"))
    decision = joblib.load(runs / "decision.joblib")
    blend = joblib.load(runs / "blend.joblib")
    proposed = decision["model"]
    features = tuned["features"]
    v1_columns = v1_features(config)

    columns = list(dict.fromkeys([*features, *v1_columns]))
    frame = load_frame(config, columns)
    extra = pd.read_parquet(config.resolve(config["data"]["features"]), columns=["group_type", "sender_first_day"])
    test = period_mask(frame["day"], period)
    train = period_mask(frame["day"], v2["protocol"]["final_train"])
    test_rows = frame.loc[test].reset_index(drop=True)
    extra = extra.loc[test].reset_index(drop=True)
    y = test_rows["label"].to_numpy()
    amounts = test_rows["amount"].to_numpy()
    days = test_rows["day"].to_numpy()
    print(f"days {period['range']}: {len(y):,} rows, {int(y.sum()):,} fraud", flush=True)

    members = load_members(runs)
    weights = tuned["blend_weights"] if proposed == "blend" else {proposed: 1.0}
    model = CardModel(members, features, weights, blend["references"])
    member_scores = model.member_scores(test_rows)
    raw = model.raw_scores(test_rows)
    probs = decision["calibrator"].transform(raw)
    logreg = joblib.load(runs / "logreg.joblib")
    logreg_raw = np.mean([predict_fraud_proba(m, test_rows[features]) for m in logreg["models"].values()], axis=0)

    # v1 is scored on its features' original types, as in its final test: float32 copies change its scores.
    v1_run = joblib.load(config.resolve("models/runs/ieee_cis/lightgbm.joblib"))
    v1_rows = pd.read_parquet(config.resolve(config["data"]["features"]), columns=v1_run["features"])
    v1_rows = v1_rows.loc[test].reset_index(drop=True)
    v1_by_seed = [predict_fraud_proba(m, v1_rows) for m in v1_run["models"].values()]
    v1_raw = np.mean(v1_by_seed, axis=0)
    del v1_rows
    v1_decision = joblib.load(config.resolve("models/runs/ieee_cis/decision.joblib"))
    v1_probs = v1_decision["calibrator"].transform(v1_raw)

    rules = rule_set(config)
    plan = ctx.section("baselines")["plan"]
    best_rule = ctx.section("baselines")["best_rule"]
    test_rules = rule_frame(config, ["calibrate" if rehearse else "test"])
    if not np.array_equal(test_rules[config.label_column].to_numpy(), y):
        raise SystemExit("the rule's rows do not line up with the model's")
    rule_probs = STAND_IN_PROBABILITY[rules.apply(test_rules, plan, best_rule)]

    if not rehearse:
        np.savez_compressed(runs / "test_days.npz", y=y, amount=amounts, day=days, v2_raw=raw, v2_probs=probs,
                            v1_raw=v1_raw, v1_probs=v1_probs, rule_probs=rule_probs)

    ranking = {"v2": side(y, raw), "v1": side(y, v1_raw), best_rule: side(y, rule_probs),
               "logistic_regression_v2_features": side(y, logreg_raw)}
    for family, scores in member_scores.items():
        ranking[f"{family}_member"] = side(y, scores)
    versus_v1 = {"pr_auc": paired_bootstrap_difference(y, raw, v1_raw),
                 "roc_auc": paired_bootstrap_difference(y, raw, v1_raw, metric="roc_auc")}
    print(f"PR-AUC v2 {ranking['v2']['pr_auc']['pr_auc']:.4f}, v1 {ranking['v1']['pr_auc']['pr_auc']:.4f}; "
          f"difference {versus_v1['pr_auc']['difference']:+.4f} [{versus_v1['pr_auc']['ci_low']:+.4f}, "
          f"{versus_v1['pr_auc']['ci_high']:+.4f}]", flush=True)

    costs = v2["costs"]
    rule_t = STAND_IN_THRESHOLDS
    under_v2_costs = {}
    for name, t in decision["thresholds_by_cap"].items():
        t_v1 = decision["v1_thresholds_by_cap"][name]
        v2_costs = ct.row_costs(y, probs, amounts, t["t_review"], t["t_block"], costs)
        v1_costs = ct.row_costs(y, v1_probs, amounts, t_v1["t_review"], t_v1["t_block"], costs)
        rule_costs = ct.row_costs(y, rule_probs, amounts, rule_t["t_review"], rule_t["t_block"], costs)
        under_v2_costs[name] = {
            "v2": ct.cost_report(y, probs, amounts, t["t_review"], t["t_block"], costs),
            "v1": ct.cost_report(y, v1_probs, amounts, t_v1["t_review"], t_v1["t_block"], costs),
            best_rule: ct.cost_report(y, rule_probs, amounts, rule_t["t_review"], rule_t["t_block"], costs),
            "v2_minus_v1": paired_cost_difference(v2_costs, v1_costs),
            "v2_minus_rule": paired_cost_difference(v2_costs, rule_costs),
        }
        point = under_v2_costs[name]["v2"]
        print(f"{name}: v2 cost {point['total_cost']:,.2f}, caught {point['fraud_caught']}, review "
              f"{point['review_rate']:.2%}, wrongful blocks {point['legit_blocked']}; v1 cost "
              f"{under_v2_costs[name]['v1']['total_cost']:,.2f}", flush=True)
    under_v2_costs["block_nothing"] = ct.cost_report(y, probs, amounts, ct.NEVER, ct.NEVER, costs)
    under_v2_costs["review_everything_cost"] = float(costs["review"] * len(y))

    old = decision["v1_costs"]
    old_probs = old["calibrator"].transform(raw)
    t_old, t_v1 = old["thresholds"], v1_decision["thresholds"]
    under_v1_costs = {
        "v2": {k: v for k, v in cost_report(y, old_probs, amounts, t_old["t_review"], t_old["t_block"]).items()
               if k in POINT_KEYS},
        "v1": {k: v for k, v in cost_report(y, v1_probs, amounts, t_v1["t_review"], t_v1["t_block"]).items()
               if k in POINT_KEYS},
        "v2_minus_v1": paired_cost_difference(
            row_costs(y, old_probs, amounts, t_old["t_review"], t_old["t_block"]),
            row_costs(y, v1_probs, amounts, t_v1["t_review"], t_v1["t_block"])),
    }

    main_cap = decision["main"]
    t_main = decision["thresholds_by_cap"][main_cap]
    t_v1_main = decision["v1_thresholds_by_cap"][main_cap]
    first_test_day = period["range"][0]
    card_age = np.where(extra["sender_first_day"].to_numpy() < first_test_day, "seen before the test period",
                        "new in the test period")
    labels = {
        "by_card": pd.Series(card_age),
        "by_product": extra["group_type"].astype("string"),
        "by_amount_quartile": pd.Series(pd.qcut(amounts, 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)),
        "by_device_type": device_types(config, test),
    }
    breakdown = {}
    for name, series in labels.items():
        breakdown[name] = {"v2": groups_report(y, probs, amounts, t_main, costs, series),
                           "v1": groups_report(y, v1_probs, amounts, t_v1_main, costs, series)}

    by_week = []
    weeks = [(122, 128), (129, 135), (136, 142), (143, 151)] if rehearse else WEEKS
    for low, high in weeks:
        mask = (days >= low) & (days <= high)
        by_week.append({"days": [low, high], "n_rows": int(mask.sum()), "n_fraud": int(y[mask].sum()),
                        "v2_pr_auc": pr_auc(y[mask], raw[mask]), "v1_pr_auc": pr_auc(y[mask], v1_raw[mask])})

    lightgbm_member = members["lightgbm"][next(iter(members["lightgbm"]))]
    importance = pd.Series(lightgbm_member.booster_.feature_importance("gain"),
                           index=lightgbm_member.booster_.feature_name()).sort_values(ascending=False)
    top = list(importance.index[:20])
    train_rows = frame.loc[train]
    drift_rows = []
    for feature in top:
        drift_rows.append({"feature": feature, **drift(train_rows[feature].to_numpy(), test_rows[feature].to_numpy())})
    del train_rows, frame
    gc.collect()

    explanations = shap_summary(lightgbm_member, test_rows[features], probs, t_main)

    calibrate_condition = ctx.section("model_v2_models")["proposed_minus_v1"]["pr_auc"]
    main_cost = under_v2_costs[main_cap]["v2_minus_v1"]
    conditions = {
        "pr_auc_calibrate_significantly_higher": bool(calibrate_condition["significant"]
                                                      and calibrate_condition["difference"] > 0),
        "pr_auc_test_significantly_higher": bool(versus_v1["pr_auc"]["significant"]
                                                 and versus_v1["pr_auc"]["difference"] > 0),
        "cost_at_main_cap_not_significantly_higher": not (main_cost["significant"] and main_cost["difference"] > 0),
    }
    register = all(conditions.values())
    registered = None
    if rehearse:
        print(f"rehearsal finished; conditions would be {conditions}; nothing written", flush=True)
        return
    if register:
        registered = register_bundle(config, model, decision, features, ranking, under_v2_costs[main_cap])
    print(f"registration conditions: {conditions}; registered: {registered}", flush=True)

    payload = {
        "model": v2["registry_version"],
        "note": "days 152-182 were already used by v1's final test: this is a second look at them, not an untouched test",
        "days": v2["protocol"]["test"]["range"],
        "n_rows": int(len(y)), "n_fraud": int(y.sum()),
        "proposed": proposed,
        "ranking": ranking,
        "v2_minus_v1": versus_v1,
        "under_v2_costs": under_v2_costs,
        "main_review_cap": v2["main_review_cap"],
        "under_v1_costs": under_v1_costs,
        "breakdown_at_main_cap": breakdown,
        "pr_auc_by_week": by_week,
        "drift_top_features": {"reference_days": v2["protocol"]["final_train"]["range"], "features": drift_rows},
        "explanations": explanations,
        "registration": {"conditions": conditions, "registered": registered},
        "best_rule": best_rule,
    }
    record("model_v2_test_days", payload, SOURCE, dataset="ieee_cis")
    (runs / DONE).write_text(json.dumps({"scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
                                         "registered": registered}, indent=2), encoding="utf-8")


def device_types(config, test_mask) -> pd.Series:
    """DeviceType (desktop, mobile or missing) for the test rows, from the raw files' identity part."""
    raw = config["data"]["raw"]
    ids = pd.read_csv(config.resolve(raw["transactions"]), usecols=["TransactionID"])
    identity = pd.read_csv(config.resolve(raw["identity"]), usecols=["TransactionID", "DeviceType"])
    joined = ids.merge(identity, on="TransactionID", how="left")["DeviceType"].fillna("missing")
    return joined.loc[test_mask].reset_index(drop=True).astype("string")


def shap_summary(model, X, probs, thresholds, n_rows: int = 20_000, seed: int = 7) -> dict:
    """Mean |SHAP| per feature on a sample of test rows, and the most common top reasons for flagged rows."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(X), size=min(n_rows, len(X)), replace=False)
    contributions = model.booster_.predict(X.iloc[sample].to_numpy(dtype=np.float64), pred_contrib=True)[:, :-1]
    names = model.booster_.feature_name()
    mean_abs = pd.Series(np.abs(contributions).mean(axis=0), index=names).sort_values(ascending=False)
    flagged = probs[sample] >= thresholds["t_review"]
    reasons: dict[str, int] = {}
    for row in contributions[flagged]:
        for index in np.argsort(-row)[:3]:
            if row[index] <= 0:
                continue
            text = reason_for(names[index])
            reasons[text] = reasons.get(text, 0) + 1
    common = sorted(reasons.items(), key=lambda item: -item[1])
    return {
        "model": "LightGBM member, first seed (TreeSHAP, log-odds)",
        "sample_rows": int(len(sample)),
        "flagged_in_sample": int(flagged.sum()),
        "top_features": [{"feature": f, "mean_abs_shap": float(v), "reason": reason_for(f)} for f, v in mean_abs.head(20).items()],
        "most_common_reasons_for_flagged": [{"reason": text, "count": count} for text, count in common],
        "reason_rule": "the three inputs that pushed the score up most, in plain words",
    }


def register_bundle(config, model, decision, features, ranking, main_point) -> str:
    from fraud.registry import save_bundle

    target = save_bundle(
        config["package"]["registry_name"], dataset="ieee_cis", model=model, feature_columns=features,
        calibrator=decision["calibrator"], thresholds=decision["thresholds_by_cap"][decision["main"]],
        metrics={"test_pr_auc": ranking["v2"]["pr_auc"]["pr_auc"], "test_roc_auc": ranking["v2"]["roc_auc"]["roc_auc"],
                 "test_cost_at_main_cap": main_point["v2"]["total_cost"]},
        train_days=list(range(1, 122)), protocol="model_v2 in configs/ieee_cis.yaml",
        extra={"costs": config["model_v2"]["costs"], "review_cap": config["model_v2"]["main_review_cap"]})
    return str(target.relative_to(config.resolve(".")))


if __name__ == "__main__":
    main()
