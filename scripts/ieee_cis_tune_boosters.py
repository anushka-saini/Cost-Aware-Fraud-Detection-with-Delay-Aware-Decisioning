"""Tune LightGBM, XGBoost and CatBoost for IEEE-CIS model v2 on the monthly folds.

Uses the features chosen by scripts/ieee_cis_feature_ablation.py and the
search spaces of the config's ``models.families`` (the ones v1 used). Each
setting's score is its mean PR-AUC over the two validation months (days 61-91
and 92-121); a study stops at its trial count or time limit
(``model_v2.models``). The studies are kept in models/runs/ieee_cis/v2/tuning.db,
so a stopped run resumes.

Then, on the same folds: logistic regression (fixed settings, for reference)
and the rank-average blend, whose weights are chosen on the first validation
month and tested on the second. The blend is kept only if it is significantly
better there than the best single model.

Days 122-182 are not loaded. Writes the section model_v2_tuning of
results/ieee_cis/metrics.json and models/runs/ieee_cis/v2/tuned_settings.json.

    python scripts/ieee_cis_tune_boosters.py
"""

from __future__ import annotations

import gc
import itertools
import json
import time

import numpy as np
import optuna
from scipy.stats import rankdata

from fraud.card_model_data import load_frame, monthly_folds, runs_dir
from fraud.evaluation import paired_bootstrap_difference, pr_auc, pr_auc_with_ci, roc_auc_with_ci
from fraud.models import predict_fraud_proba
from fraud.pipeline.config import load_config
from fraud.pipeline.context import dataset_settings
from fraud.results import record
from fraud.tuning import build_model, suggest_params

SOURCE = "scripts/ieee_cis_tune_boosters.py"
LAST_SELECTION_DAY = 121
BOOSTERS = ["lightgbm", "xgboost", "catboost"]


def prepared_folds(frame, features, folds):
    out = []
    for train, validate in folds:
        out.append((frame.loc[train, features], frame.loc[train, "label"].to_numpy(),
                    frame.loc[validate, features], frame.loc[validate, "label"].to_numpy()))
    return out


def tune(family, space, folds, budget, storage, seed, startup) -> optuna.Study:
    def objective(trial):
        params = suggest_params(family, trial, space)
        scores = []
        for i, (X, y, X_val, y_val) in enumerate(folds):
            model = build_model(family, params, seed).fit(X, y)
            scores.append(pr_auc(y_val, predict_fraud_proba(model, X_val)))
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_pr_auc", scores)
        print(f"  {family} trial {trial.number}: mean fold PR-AUC {np.mean(scores):.4f} {scores}", flush=True)
        return float(np.mean(scores))

    study = optuna.create_study(study_name=family, storage=storage, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=startup))
    finished = len([t for t in study.trials if t.state.is_finished()])
    remaining = budget["trials"] - finished
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, timeout=budget["minutes"] * 60)
    return study


def fold_scores(family, params, folds, seed) -> list[np.ndarray]:
    return [predict_fraud_proba(build_model(family, params, seed).fit(X, y), X_val) for X, y, X_val, _ in folds]


def percentiles(scores: np.ndarray) -> np.ndarray:
    return rankdata(scores) / len(scores)


def blend(scores_by_model: dict, weights: dict) -> np.ndarray:
    return sum(weights[name] * percentiles(scores_by_model[name]) for name in weights)


def weight_grid(names: list[str], spacing: float) -> list[dict]:
    n_points = int(round(1 / spacing))
    grid = []
    for counts in itertools.product(range(n_points + 1), repeat=len(names)):
        if sum(counts) == n_points:
            grid.append({name: count / n_points for name, count in zip(names, counts, strict=True)})
    return grid


def summary(y, scores) -> dict:
    return {"pr_auc": pr_auc_with_ci(y, scores), "roc_auc": roc_auc_with_ci(y, scores)}


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    v2 = config["model_v2"]
    runs = runs_dir(config)
    features = json.loads((runs / "chosen_features.json").read_text(encoding="utf-8"))
    frame = load_frame(config, features)
    frame = frame[frame["day"] <= LAST_SELECTION_DAY].reset_index(drop=True)
    folds = prepared_folds(frame, features, monthly_folds(config, frame["day"]))
    del frame
    gc.collect()
    seed = config["seeds"]["search"]
    startup = config["models"]["pruner_startup_trials"]
    storage = f"sqlite:///{(runs / 'tuning.db').as_posix()}"
    y_folds = [y_val for _, _, _, y_val in folds]
    y_pooled = np.concatenate(y_folds)

    results, settings, scores = {}, {}, {}
    for family in BOOSTERS:
        started = time.time()
        space = config["models"]["families"][family]["space"]
        study = tune(family, space, folds, v2["models"][family], storage, seed, startup)
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        params = suggest_params(family, optuna.trial.FixedTrial(study.best_trial.params), space)
        settings[family] = params
        scores[family] = fold_scores(family, params, folds, seed)
        pooled = np.concatenate(scores[family])
        results[family] = {
            "trials_complete": len(complete), "trials_pruned": len(pruned),
            "best_trial": study.best_trial.number, "best_mean_fold_pr_auc": study.best_value,
            "best_fold_pr_auc": study.best_trial.user_attrs.get("fold_pr_auc"),
            "params": params, "validation_pooled": summary(y_pooled, pooled),
            "minutes": round((time.time() - started) / 60, 1),
        }
        print(f"{family}: best mean fold PR-AUC {study.best_value:.4f} after {len(complete)} trials "
              f"({len(pruned)} pruned), {results[family]['minutes']} min", flush=True)
        gc.collect()

    logreg_params = {"C": v2["models"]["logreg"]["C"], "fraud_weight": 1.0}
    logreg_scores = fold_scores("logreg", logreg_params, folds, seed)
    results["logreg"] = {"params": logreg_params,
                         "validation_pooled": summary(y_pooled, np.concatenate(logreg_scores))}

    best_single = max(BOOSTERS, key=lambda f: results[f]["best_mean_fold_pr_auc"])
    rule = v2["models"]["blend"]
    choose, test = rule["choose_on_fold"], rule["test_on_fold"]
    on_choose = {f: scores[f][choose] for f in BOOSTERS}
    candidates = []
    for weights in weight_grid(BOOSTERS, rule["weight_spacing"]):
        candidates.append((pr_auc(y_folds[choose], blend(on_choose, weights)), weights))
    best_value, best_weights = max(candidates, key=lambda c: c[0])
    on_test = {f: scores[f][test] for f in BOOSTERS}
    blended = blend(on_test, best_weights)
    single = scores[best_single][test]
    difference = paired_bootstrap_difference(y_folds[test], blended, single)
    keep_blend = bool(difference["significant"] and difference["difference"] > 0)
    proposed = "blend" if keep_blend else best_single
    fold_days = [fold["validate"]["range"] for fold in v2["protocol"]["folds"]]
    print(f"blend {best_weights}: fold {test} difference vs {best_single} {difference['difference']:+.4f} "
          f"[{difference['ci_low']:+.4f}, {difference['ci_high']:+.4f}]; proposed {proposed}", flush=True)

    payload = {
        "model": v2["registry_version"],
        "selection": "mean PR-AUC over the two validation months (days 61-91 and 92-121), each trained on the earlier days",
        "n_features": len(features),
        "families": results,
        "best_single_model": best_single,
        "blend": {
            "how": "weighted average of each model's percentile rank",
            "weights_chosen_on_validation_days": fold_days[choose],
            "weights": best_weights,
            "pr_auc_on_choice_month": best_value,
            "tested_on_validation_days": fold_days[test],
            "pr_auc_difference_blend_minus_best_single": difference,
            "kept": keep_blend,
        },
        "proposed": proposed,
    }
    record("model_v2_tuning", payload, SOURCE, dataset="ieee_cis")
    tuned = {"features": features, "settings": settings, "logreg": logreg_params, "blend_weights": best_weights,
             "proposed": proposed, "best_single_model": best_single}
    (runs / "tuned_settings.json").write_text(json.dumps(tuned, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
