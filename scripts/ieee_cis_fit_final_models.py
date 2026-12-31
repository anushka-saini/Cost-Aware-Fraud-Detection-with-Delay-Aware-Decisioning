"""Fit IEEE-CIS model v2's final models on days 1-121 and score the calibration days (122-151).

Uses the features and settings chosen by scripts/ieee_cis_tune_boosters.py:
LightGBM with five seeds, XGBoost and CatBoost with three (``model_v2.models``),
logistic regression for reference, and the blend if it was kept. Each
model's score is the average over its seeds. The blend averages each model's
percentile among its own calibration-day scores, so the same reference is
used later for any new transaction.

Compares the proposed model with v1 on the calibration days (paired
bootstrap): the first registration condition. Days 152-182 are not loaded.

Writes models/runs/ieee_cis/v2/ (the models and the calibration-day scores;
not in git) and the section model_v2_models of results/ieee_cis/metrics.json.

    python scripts/ieee_cis_fit_final_models.py
"""

from __future__ import annotations

import gc
import json
import time

import joblib
import numpy as np

from fraud.card_model_data import load_frame, period_mask, runs_dir
from fraud.evaluation import paired_bootstrap_difference, pr_auc, pr_auc_with_ci, roc_auc_with_ci
from fraud.models import predict_fraud_proba
from fraud.pipeline.config import load_config
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.results import record
from fraud.tuning import build_model

SOURCE = "scripts/ieee_cis_fit_final_models.py"
BOOSTERS = ["lightgbm", "xgboost", "catboost"]


def percentile_against(reference_sorted: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Each score's share of reference scores at or below it."""
    return np.searchsorted(reference_sorted, scores, side="right") / len(reference_sorted)


def blend_scores(member_scores: dict, references: dict, weights: dict) -> np.ndarray:
    total = np.zeros(len(next(iter(member_scores.values()))))
    for name, weight in weights.items():
        total += weight * percentile_against(references[name], member_scores[name])
    return total


def summary(y, scores) -> dict:
    return {"pr_auc": pr_auc_with_ci(y, scores), "roc_auc": roc_auc_with_ci(y, scores)}


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    v2 = config["model_v2"]
    runs = runs_dir(config)
    tuned = json.loads((runs / "tuned_settings.json").read_text(encoding="utf-8"))
    features = tuned["features"]
    frame = load_frame(config, features)
    train = period_mask(frame["day"], v2["protocol"]["final_train"])
    calibrate = period_mask(frame["day"], v2["protocol"]["calibrate"])
    X_train, y_train = frame.loc[train, features], frame.loc[train, "label"].to_numpy()
    X_cal = frame.loc[calibrate, features]
    y_cal = frame.loc[calibrate, "label"].to_numpy()
    amount_cal = frame.loc[calibrate, "amount"].to_numpy()
    day_cal = frame.loc[calibrate, "day"].to_numpy()
    del frame
    gc.collect()

    scores, results = {}, {}
    for family in [*BOOSTERS, "logreg"]:
        started = time.time()
        params = tuned["logreg"] if family == "logreg" else tuned["settings"][family]
        seeds = [config["seeds"]["search"]] if family == "logreg" else v2["models"][family]["final_seeds"]
        models, by_seed = {}, {}
        for seed in seeds:
            model = build_model(family, params, seed).fit(X_train, y_train)
            models[seed] = model
            by_seed[seed] = predict_fraud_proba(model, X_cal)
        scores[family] = np.mean(list(by_seed.values()), axis=0)
        joblib.dump({"family": family, "params": params, "features": features, "models": models},
                    runs / f"{family}.joblib")
        results[family] = {**summary(y_cal, scores[family]),
                           "pr_auc_by_seed": {str(s): pr_auc(y_cal, v) for s, v in by_seed.items()},
                           "seeds": seeds, "minutes": round((time.time() - started) / 60, 1)}
        print(f"{family}: calibration-day PR-AUC {results[family]['pr_auc']['pr_auc']:.4f} "
              f"({results[family]['minutes']} min)", flush=True)
        del models
        gc.collect()

    references = {name: np.sort(scores[name]) for name in BOOSTERS}
    scores["blend"] = blend_scores({n: scores[n] for n in BOOSTERS}, references, tuned["blend_weights"])
    results["blend"] = {**summary(y_cal, scores["blend"]), "weights": tuned["blend_weights"]}
    joblib.dump({"weights": tuned["blend_weights"], "references": references}, runs / "blend.joblib")
    proposed = tuned["proposed"]

    ctx = StageContext(config, "v2", "final models", log=print)
    v1_scores = ctx.load_arrays("comparison_scores.npz")
    v1_name = ctx.section("leaderboard")["proposed"]
    if not (np.array_equal(v1_scores["y"], y_cal) and np.array_equal(v1_scores["amount"], amount_cal)):
        raise SystemExit("v1's calibration-day rows do not line up with v2's")
    v1_raw = v1_scores[v1_name]
    versus_v1 = {"pr_auc": paired_bootstrap_difference(y_cal, scores[proposed], v1_raw),
                 "roc_auc": paired_bootstrap_difference(y_cal, scores[proposed], v1_raw, metric="roc_auc")}
    print(f"{proposed} minus v1 on the calibration days: PR-AUC {versus_v1['pr_auc']['difference']:+.4f} "
          f"[{versus_v1['pr_auc']['ci_low']:+.4f}, {versus_v1['pr_auc']['ci_high']:+.4f}]", flush=True)

    np.savez_compressed(runs / "calibration_scores.npz", y=y_cal, amount=amount_cal, day=day_cal, v1=v1_raw,
                        **{name: values for name, values in scores.items()})
    payload = {
        "model": v2["registry_version"],
        "trained_on_days": v2["protocol"]["final_train"]["range"],
        "scored_on_days": v2["protocol"]["calibrate"]["range"],
        "n_rows": int(len(y_cal)), "n_fraud": int(y_cal.sum()),
        "n_features": len(features),
        "models": results,
        "v1": {"model": v1_name, **summary(y_cal, v1_raw)},
        "proposed": proposed,
        "proposed_minus_v1": versus_v1,
    }
    record("model_v2_models", payload, SOURCE, dataset="ieee_cis")


if __name__ == "__main__":
    main()
