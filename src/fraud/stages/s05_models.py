"""05 Models: which model families, tuned fairly?

Research mode (a new dataset):

* every family in ``models.families`` is tuned with Optuna on the config's
  time folds (inside train + tune), with the same trial budget rules for all;
* the best setting is refitted with every final seed on the training period;
* all of them are compared on the calibration period (``fraud.pipeline.selection``):
  intervals, paired tests with Holm correction, the check-day cost.

The test period is never loaded. A family whose saved run matches the
current config is reused, so a long search can be resumed.

Frozen mode (PaySim, model v3): nothing is tuned or refitted except the two
deterministic LightGBM refits the reproduction gate asks for. Every model's
days 11-13 scores are recomputed from model v3's saved models and checked against
the scores model v3 saved; then the same comparison code rebuilds model v3's leaderboard,
which is checked number by number against the record.
"""

from __future__ import annotations

import time
from collections import Counter

import joblib
import numpy as np

from fraud.evaluation import paired_bootstrap_difference, pr_auc
from fraud.models import make_lgbm, predict_fraud_proba
from fraud.pipeline.dataset import feature_columns, load_frame, xy
from fraud.pipeline.report import ci, days_text, diff_ci, fmt, table
from fraud.pipeline.selection import Comparison
from fraud.stages.s02_splits import check_frozen

TITLE = "Models"
QUESTION = "Which model families, tuned fairly?"
SECTIONS = ["models", "folds", "periods", "seeds", "statistics", "decisions", "check_day", "check_days", "features", "frozen"]
UPSTREAM = ["splits", "features"]
SEARCH_PERIODS = ["train", "tune", "calibrate"]

# Recorded model v3 key -> the pipeline's name for it.
ALIASES = {
    "main_lightgbm": "reference_model", "tuning_vs_v2_settings": "reference_vs_simpler", "proposed_v3": "proposed",
    "proposed_v3_vs_v2_deployed": "proposed_vs_baseline", "day_13": "check_day",
    "days_11_12_cost_at_these_thresholds": "fit_days_cost_at_these_thresholds", "vs_main_lightgbm": "vs_reference",
    "vs_v2_deployed": "vs_baseline", "roc_vs_main_lightgbm": "roc_vs_reference",
    "verdict_vs_main_lightgbm": "verdict_vs_reference", "verdict_vs_v2_deployed": "verdict_vs_baseline",
    "cost_minus_v2_deployed": "cost_minus_baseline",
}


def files(ctx):
    paths = []
    if ctx.config.frozen:
        fz = ctx.config["frozen"]
        paths = [ctx.config.resolve(f"{fz['runs']}/{f}.joblib") for f in fz["families"]]
        paths += [ctx.config.resolve(fz["incumbent"]["run"]), ctx.config.resolve(fz["autoencoder"]["run"])]
    return paths


def labels_for(config) -> dict:
    labels = {f: spec["label"] for f, spec in config["models"]["families"].items()}
    if config.frozen:
        fz = config["frozen"]
        labels = {fz["incumbent"]["name"]: fz["incumbent"]["label"], fz["ladder_model"]["name"]: fz["ladder_model"]["label"],
                  fz["autoencoder"]["name"]: fz["autoencoder"]["label"], **labels}
    return {**labels, "stacked": "Stacked ensemble"}


def comparison_data(ctx, features):
    config = ctx.config
    frame = load_frame(config, features, SEARCH_PERIODS)
    X_val, y_val = xy(frame, config, config.days("calibrate"), features)
    days = frame.loc[X_val.index, config.day_column].to_numpy()
    return frame, X_val, y_val, days


# ---------------------------------------------------------------------------
# Research mode
# ---------------------------------------------------------------------------

def run_research(ctx):
    from fraud.tuning import final_params, fit_model, run_search

    config = ctx.config
    check_frozen(ctx)
    models = config["models"]
    features = feature_columns(config)
    frame, X_val, y_val, days = comparison_data(ctx, features)
    amounts = X_val[config.amount_column].to_numpy() if config.amount_column in X_val else \
        frame.loc[X_val.index, config.amount_column].to_numpy()
    X_train, y_train = xy(frame, config, config.days("train"), features)
    ctx.log(f"train {len(y_train):,} rows ({int(y_train.sum())} fraud); calibrate {len(y_val):,} rows ({int(y_val.sum())} fraud)")
    storage = f"sqlite:///{(ctx.runs_dir / 'optuna.db').as_posix()}"
    neural = set(models.get("neural", []))
    shares = models.get("net_legit_share", {})
    run_families = models.get("run") or list(models["families"])
    signature = config.hash("models", "folds", "periods", "seeds", "features")

    raw, tuning = {}, {}
    for family in run_families:
        spec = models["families"][family]
        path = ctx.runs_dir / f"{family}.joblib"
        if path.exists():
            saved = joblib.load(path)
            if saved.get("signature") == signature and saved["features"] == features:
                ctx.log(f"{family}: reusing the saved run (same config)")
                raw[family], tuning[family] = saved["validation_raw"], saved["tuning"]
                continue
        start = time.time()
        ctx.log(f"{family}: {spec['trials']} trials on folds {config.folds}")
        study = run_search(family, frame, features, bool(models.get("amount_weights", False)), int(spec["trials"]), storage,
                           log=ctx.log, folds=config.folds, space=spec["space"], seed=config.search_seed,
                           pruner_startup_trials=int(models.get("pruner_startup_trials", 5)),
                           day_column=config.day_column, label_column=config.label_column,
                           amount_column=config.amount_column, net_legit_share=shares,
                           net_validation_legit_share=float(models.get("net_validation_legit_share", 0.25)))
        params = final_params(family, study, spec["space"], neural)
        fitted, scores = {}, {}
        for seed in config.final_seeds:
            fitted[seed] = fit_model(family, params, seed, X_train, y_train, None, net_legit_share=shares)
            scores[seed] = predict_fraud_proba(fitted[seed], X_val)
            ctx.log(f"  seed {seed}: calibration-period PR-AUC {pr_auc(y_val, scores[seed]):.4f}")
        trials = [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params, **t.user_attrs}
                  for t in study.trials]
        tuning[family] = {"label": spec["label"], "trial_budget": int(spec["trials"]),
                          "trial_states": dict(Counter(t["state"] for t in trials)),
                          "best_mean_fold_pr_auc": study.best_value, "best_params": params,
                          "minutes": (time.time() - start) / 60, "trials": trials}
        joblib.dump({"family": family, "params": params, "features": features, "models": fitted,
                     "validation_raw": scores, "tuning": tuning[family], "signature": signature}, path, compress=3)
        raw[family] = scores

    comparison = Comparison(config, y_val, amounts, days)
    payload, ensembles, stacker = comparison.leaderboard(raw, labels_for(config), log=ctx.log)
    payload["setup"] = {"train_periods": ["train"], "features": len(features), "amount_weights": bool(models.get("amount_weights", False))}
    payload["tuning"] = {f: {k: v for k, v in t.items() if k != "trials"} for f, t in tuning.items()}
    ctx.record("leaderboard", payload)
    ctx.save_arrays("comparison_scores.npz", y=y_val, day=days, amount=amounts, **ensembles)
    if stacker is not None:
        joblib.dump({"stacker": stacker, "members": payload["leaderboard"]["stacked"]["members"]}, ctx.runs_dir / "stacker.joblib")
    write_report(ctx, payload)
    return {"proposed": payload["proposed"], "reference": payload["reference_model"]}


# ---------------------------------------------------------------------------
# Frozen mode (PaySim model v3)
# ---------------------------------------------------------------------------

def max_difference(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def run_frozen(ctx):
    from fraud.features import FEATURE_SETS
    from fraud.pipeline.reproduce import compare
    from fraud.tuning import fit_model

    config = ctx.config
    fz = config["frozen"]
    runs = config.resolve(fz["runs"])
    search_features = FEATURE_SETS[config["features"]["search_frame_set"]]
    features = feature_columns(config)
    frame, X_val, y_val, days = comparison_data(ctx, search_features)
    amounts = X_val[config.amount_column].to_numpy()
    saved_scores = np.load(config.resolve(fz["validation_scores"]))
    assert np.array_equal(saved_scores["y"], y_val) and np.array_equal(saved_scores["day"], days), "row order differs from model v3"
    ctx.log(f"calibration period: {len(y_val):,} rows, {int(y_val.sum())} fraud (same rows and order as model v3)")

    raw, prediction_check = {}, {}
    incumbent = joblib.load(config.resolve(fz["incumbent"]["run"]))
    inc_features = FEATURE_SETS[fz["incumbent"]["features"]]
    raw[fz["incumbent"]["name"]] = {s: predict_fraud_proba(m, X_val[inc_features]) for s, m in incumbent["models"].items()}

    # The ladder model: LightGBM with model v2's settings, refitted (deterministic).
    X_train, y_train = xy(frame, config, config.days("train"), features)
    ladder = fz["ladder_model"]
    raw[ladder["name"]] = {s: predict_fraud_proba(make_lgbm(s, scale_pos_weight=ladder["scale_pos_weight"]).fit(X_train, y_train),
                                                  X_val[features]) for s in config.final_seeds}
    ctx.log(f"refitted {ladder['name']} ({len(config.final_seeds)} seeds)")

    tuning_record = {}
    for family in fz["families"]:
        run = joblib.load(runs / f"{family}.joblib")
        recomputed = {s: predict_fraud_proba(m, X_val[run["features"]]) for s, m in run["models"].items()}
        prediction_check[family] = {"max_abs_difference_vs_saved_scores": max(
            max_difference(recomputed[s], run["validation_raw"][s]) for s in recomputed)}
        raw[family] = recomputed
        tuning_record[family] = run["params"]
        ctx.log(f"{family:15s} scores recomputed from the saved models; largest difference from model v3's saved scores "
                f"{prediction_check[family]['max_abs_difference_vs_saved_scores']:.3g}")
    autoencoder = joblib.load(config.resolve(fz["autoencoder"]["run"]))
    raw[fz["autoencoder"]["name"]] = {s: a.anomaly_score(X_val[autoencoder["feature_columns"]])
                                      for s, a in autoencoder["autoencoders"].items()}

    # The LightGBM refit check: model v3's 5 seeds retrained from the saved settings.
    v3 = joblib.load(runs / f"{config['final_test']['challenger']}.joblib")
    refit = {s: predict_fraud_proba(fit_model(v3["family"], v3["params"], s, X_train, y_train), X_val[features])
             for s in config.final_seeds}
    refit_check = {
        "what": "model v3's tuned LightGBM retrained from its saved settings on days 5-7, all 5 seeds, scored on days 11-13",
        "max_abs_difference_vs_saved_scores": max(max_difference(refit[s], v3["validation_raw"][s]) for s in refit),
        "pr_auc_refit_ensemble": pr_auc(y_val, np.mean(list(refit.values()), axis=0)),
        "pr_auc_saved_ensemble": pr_auc(y_val, np.mean(list(v3["validation_raw"].values()), axis=0)),
    }
    refit_check["passed"] = refit_check["max_abs_difference_vs_saved_scores"] <= 1e-6
    ctx.log(f"LightGBM refit: largest score difference {refit_check['max_abs_difference_vs_saved_scores']:.3g}")

    comparison = Comparison(config, y_val, amounts, days)
    payload, ensembles, _ = comparison.leaderboard(raw, labels_for(config), log=ctx.log)
    record = ctx.legacy_record()
    payload["setup"] = record["model_comparison_ladder"]["chosen"]
    ensemble_check = {name: max_difference(ensembles[name], saved_scores[name]) for name in ensembles if name in saved_scores}

    # model_tuning: the recorded tuning summary, with the seed scores recomputed.
    tuning = tuning_payload(config, y_val, raw)
    ladder_payload = ladder_reproduction(ctx, record["model_comparison_ladder"])

    reproduction = {
        "model_comparison": compare(record["model_comparison"], payload, aliases=ALIASES),
        "model_tuning": compare(record["model_tuning"], tuning),
        "model_comparison_ladder": compare(record["model_comparison_ladder"], ladder_payload),
        "saved_model_scores": {"max_abs_difference_by_family": prediction_check,
                               "passed": all(v["max_abs_difference_vs_saved_scores"] <= 1e-6 for v in prediction_check.values())},
        "saved_ensembles": {"max_abs_difference": ensemble_check, "passed": all(v <= 1e-6 for v in ensemble_check.values())},
        "lightgbm_refit": refit_check,
    }
    ctx.record("leaderboard", payload)
    ctx.record("reproduction_05", reproduction)
    ctx.save_arrays("comparison_scores.npz", y=y_val, day=days, amount=amounts, **ensembles)
    write_report(ctx, payload)
    return {"proposed": payload["proposed"], "reproduction": {k: v.get("passed") for k, v in reproduction.items()}}


def tuning_payload(config, y_val, raw) -> dict:
    import json
    families = {}
    for family in config["frozen"]["families"]:
        tuning = json.loads(config.resolve(f"results/model_comparison/tuning/{family}.json").read_text(encoding="utf-8"))
        seed_scores = {int(s): pr_auc(y_val, v) for s, v in raw[family].items()}
        families[family] = {
            "label": tuning["label"], "trial_budget": tuning["n_trials"],
            "trial_states": dict(Counter(t["state"] for t in tuning["trials"])),
            "best_mean_fold_pr_auc": tuning["best_fold_pr_auc"], "best_params": tuning["best_params"],
            "training_rows": tuning.get("training_rows", "all rows of days 5-7"), "minutes": tuning["minutes"],
            "days_11_13_pr_auc_by_seed": {str(k): v for k, v in seed_scores.items()},
            "days_11_13_pr_auc_seed_mean": float(np.mean(list(seed_scores.values()))),
            "days_11_13_pr_auc_seed_std": float(np.std(list(seed_scores.values()))),
            "days_11_13_pr_auc_5_seed_average": pr_auc(y_val, np.mean(list(raw[family].values()), axis=0)),
        }
    return {"setup": json.loads(config.resolve("results/model_comparison/ladder.json").read_text(encoding="utf-8"))["chosen"],
            "folds": [[t, v] for t, v in config.folds], "final_seeds": config.final_seeds, "families": families,
            "not_finished": [f for f in config["models"]["families"] if f not in families]}


def ladder_reproduction(ctx, recorded: dict) -> dict:
    """Model v3's ladder (one change at a time) recomputed from its saved scores."""
    saved = np.load(ctx.config.resolve(ctx.config["frozen"]["ladder_scores"]))
    y = saved["y"]
    steps, best_name = [], recorded["steps"][0]["step"]
    best_scores = saved[best_name]
    steps.append({"step": best_name, "config": recorded["steps"][0]["config"], "pr_auc": pr_auc(y, best_scores)})
    for step in recorded["steps"][1:]:
        scores = saved[step["step"]]
        test = paired_bootstrap_difference(y, scores, best_scores)
        keep = bool(test["significant"] and test["difference"] > 0)
        steps.append({"step": step["step"], "config": step["config"], "compared_with": best_name,
                      "pr_auc": pr_auc(y, scores), "paired_test": test, "kept": keep})
        if keep:
            best_name, best_scores = step["step"], scores
    sets = list(recorded["balance_check"]["pr_auc"])
    balance = {f: saved[f"balance_check_{f}"] for f in sets}
    return {"steps": steps, "chosen": recorded["chosen"], "chosen_step": best_name, "balance_check": {
        "data_setup": recorded["balance_check"]["data_setup"], "pr_auc": {f: pr_auc(y, s) for f, s in balance.items()},
        "v3_no_balance_minus_v2_no_balance": paired_bootstrap_difference(y, balance["v3_no_balance"], balance["v2_no_balance"])}}


def run(ctx):
    return run_frozen(ctx) if ctx.config.frozen else run_research(ctx)


def write_report(ctx, payload):
    board = payload["leaderboard"]
    order = sorted((n for n in board if "pr_auc" in board[n]), key=lambda n: -board[n]["pr_auc"]["pr_auc"])
    rows = []
    for name in order:
        r = board[name]
        rows.append([r["label"], ci(r["pr_auc"], "pr_auc"), r["check_day"]["operating_point"]["total_cost"],
                     r["verdict_vs_reference"], r.get("verdict_vs_baseline", "–")])
    if "stacked" in board:
        r = board["stacked"]
        rows.append([r["label"] + " (check day only)", ci(r["check_day"]["pr_auc"], "pr_auc"),
                     r["check_day"]["operating_point"]["total_cost"], r["verdict_vs_reference"], r.get("verdict_vs_baseline", "–")])
    config = ctx.config
    body = [
        f"Every model is compared on the calibration period, {fmt(len(config.days('calibrate')))} days "
        f"({', '.join(map(str, config.days('calibrate')))}). Hyperparameters were chosen on folds inside train + tune. "
        "\"Better\" and \"worse\" need a paired bootstrap win that survives a Holm correction across all models; "
        "anything else is \"comparable\".",
        table(["model", "PR-AUC [95% CI]", "check-day cost", f"vs {payload['reference_model']}",
               f"vs {config['models'].get('baseline') or '–'}"], rows, ["auto", "auto", "money", "auto", "auto"]),
        f"Check-day cost: calibration and thresholds fitted on the period's other days, cost measured on "
        f"{days_text(config.check_days)} (out of sample).",
        f"**Proposed model: {payload['proposed']}** (reference: {payload['reference_model']}).",
    ]
    if payload.get("reference_vs_simpler"):
        body.append(f"Tuned reference against its simpler version: PR-AUC difference {diff_ci(payload['reference_vs_simpler'])}.")
    ctx.write_report(TITLE, "\n\n".join(body))
