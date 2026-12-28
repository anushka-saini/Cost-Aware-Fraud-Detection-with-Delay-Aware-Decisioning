"""Model search: Optuna on time-ordered folds, then a refit with several seeds.

Everything that was a number here (folds, seeds, trial budgets, search
spaces, the networks' sampling shares) now comes from the dataset config,
``configs/<dataset>.yaml``. The module-level names below are PaySim's
values, kept so the model v3 scripts in ``archive/`` still run unchanged.

How the days are used (PaySim, model v3):

* Hyperparameters: two time-ordered folds inside days 5-10
  (train 5-7 -> validate 8-10, and train 5-8 -> validate 9-10).
  The score of a setting is its mean PR-AUC over the folds.
* Final models: refitted on the training window with 5 seeds.
* Days 11-13: calibration, thresholds and choosing between models.
* Days 14-16 (held-out) are never loaded here.
"""

import numpy as np
import optuna

from fraud.data import get_days, load_dense
from fraud.evaluation import pr_auc
from fraud.models import (
    ScaledLogisticRegression,
    make_catboost,
    make_lgbm,
    make_rf,
    make_xgb,
    predict_fraud_proba,
)
from fraud.nets import NeuralNetClassifier
from fraud.pipeline.config import load_config

_PAYSIM = load_config("paysim")
_MODELS = _PAYSIM["models"]

FOLDS = _PAYSIM.folds
VALIDATION_DAYS = _PAYSIM.days("calibrate")
FINAL_SEEDS = _PAYSIM.final_seeds
FIRST_HELD_OUT_DAY = _PAYSIM.days("test")[0]

NEURAL = set(_MODELS["neural"])
LABELS = {family: spec["label"] for family, spec in _MODELS["families"].items()}
SPACES = {family: spec["space"] for family, spec in _MODELS["families"].items()}

# Optuna trials per family. Lower for the slow networks: on the development
# laptop's CPU one FT-Transformer epoch takes about 90 s and one TabM epoch
# about 3 minutes. ResNet was cut from 30 to 10 trials on 5 Nov to keep model
# work inside its time budget (it had finished 5 trials by then).
TRIALS = {family: spec["trials"] for family, spec in _MODELS["families"].items()}

# Networks train on all fraud rows plus this share of legitimate rows (CPU time).
# Their early-stopping checks use a share of the validation fold's legitimate rows.
NET_LEGIT_SHARE = dict(_MODELS["net_legit_share"])
NET_VALIDATION_LEGIT_SHARE = float(_MODELS["net_validation_legit_share"])


def load_search_frame(features):
    """PaySim days 5-13 with the given features. The held-out days are dropped first."""
    frame = load_dense(features)
    return frame[frame["day_bucket"] < FIRST_HELD_OUT_DAY]


def amount_weights(X, y, amount_column: str = "amount"):
    """Sample weights: 1 for legitimate rows; for fraud rows log(1 + amount),
    scaled so the average fraud weight is 1. A missed fraud costs its amount,
    so bigger frauds count a bit more."""
    weights = np.ones(len(y))
    is_fraud = np.asarray(y) == 1
    log_amount = np.log1p(X[amount_column].to_numpy()[is_fraud])
    weights[is_fraud] = log_amount / log_amount.mean()
    return weights


def keep_some_legit(y, share, seed):
    """Boolean mask: every fraud row and a random ``share`` of legitimate rows."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    return (y == 1) | (rng.random(len(y)) < share)


# ---------------------------------------------------------------------------
# Search spaces (from the config)
# ---------------------------------------------------------------------------

def suggest(trial: optuna.Trial, name: str, spec):
    """One parameter from its config entry.

    ``{float: [low, high], log: true}``, ``{int: [low, high], step: 50}``,
    ``{choices: [...]}``, or a plain value that is fixed.
    """
    if not isinstance(spec, dict):
        return spec
    if "float" in spec:
        low, high = spec["float"]
        return trial.suggest_float(name, float(low), float(high), log=bool(spec.get("log", False)))
    if "int" in spec:
        low, high = spec["int"]
        kwargs = {"log": True} if spec.get("log") else {"step": int(spec.get("step", 1))}
        return trial.suggest_int(name, int(low), int(high), **kwargs)
    if "choices" in spec:
        return trial.suggest_categorical(name, list(spec["choices"]))
    raise ValueError(f"Unknown search-space entry for {name!r}: {spec}")


def suggest_params(family: str, trial: optuna.Trial, space: dict | None = None) -> dict:
    """A full parameter set for one trial, in the config's order."""
    space = SPACES[family] if space is None else space
    return {name: suggest(trial, name, spec) for name, spec in space.items()}


def build_model(family: str, params: dict, seed: int):
    params = dict(params)
    if family == "logreg":
        return ScaledLogisticRegression(seed=seed, **params)
    if family == "random_forest":
        return make_rf(seed, fraud_weight=params.pop("fraud_weight"), **params)
    if family == "lightgbm":
        return make_lgbm(seed, **params)
    if family == "xgboost":
        return make_xgb(seed, **params)
    if family == "catboost":
        return make_catboost(seed, **params)
    if family in NEURAL or family in ("mlp", "resnet", "ft_transformer", "tabm"):
        return NeuralNetClassifier(family, seed=seed, **params)
    raise ValueError(f"Unknown family {family!r}")


def fit_model(family, params, seed, X, y, weights=None, X_val=None, y_val=None,
              net_legit_share=None, net_validation_legit_share=None):
    """Fit one model. Networks see all fraud rows and a share of the legitimate
    ones; with validation data they stop early (see ``best_epoch_``)."""
    model = build_model(family, params, seed)
    shares = NET_LEGIT_SHARE if net_legit_share is None else net_legit_share
    if family not in shares:
        return model.fit(X, y, sample_weight=weights)

    validation_share = NET_VALIDATION_LEGIT_SHARE if net_validation_legit_share is None else net_validation_legit_share
    keep = keep_some_legit(y, shares[family], seed)
    X, y = X[keep], np.asarray(y)[keep]
    weights = None if weights is None else np.asarray(weights)[keep]
    if X_val is not None:
        check = keep_some_legit(y_val, validation_share, seed)
        X_val, y_val = X_val[check], np.asarray(y_val)[check]
    return model.fit(X, y, X_val, y_val, sample_weight=weights)


# ---------------------------------------------------------------------------
# The search itself
# ---------------------------------------------------------------------------

def run_search(family, frame, features, use_amount_weights, n_trials, storage, log=print, *,
               folds=None, space=None, seed=None, pruner_startup_trials=None, day_column="day_bucket",
               label_column="isFraud", amount_column="amount", net_legit_share=None,
               net_validation_legit_share=None):
    """Optuna (TPE sampler) on the time folds. Returns the finished study.

    A trial that is clearly worse than the median after the first fold is
    stopped early (Optuna's MedianPruner) to save time. Defaults are PaySim's.
    """
    folds = FOLDS if folds is None else folds
    seed = _PAYSIM.search_seed if seed is None else seed
    startup = _MODELS["pruner_startup_trials"] if pruner_startup_trials is None else pruner_startup_trials
    shares = NET_LEGIT_SHARE if net_legit_share is None else net_legit_share
    prepared = []
    for train_days, val_days in folds:
        X, y = get_days(frame, train_days, features, day_column, label_column)
        X_val, y_val = get_days(frame, val_days, features, day_column, label_column)
        weights = amount_weights(X, y, amount_column) if use_amount_weights else None
        prepared.append((X, y, weights, X_val, y_val))

    def objective(trial):
        params = suggest_params(family, trial, space)
        scores, epochs = [], []
        for i, (X, y, weights, X_val, y_val) in enumerate(prepared):
            model = fit_model(family, params, seed, X, y, weights, X_val, y_val, shares, net_validation_legit_share)
            scores.append(pr_auc(y_val, predict_fraud_proba(model, X_val)))
            if family in shares:
                epochs.append(model.best_epoch_)
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_pr_auc", scores)
        if epochs:
            trial.set_user_attr("best_epochs", epochs)
        log(f"  trial {trial.number:3d}: mean fold PR-AUC {np.mean(scores):.4f}  {scores}")
        return float(np.mean(scores))

    study = optuna.create_study(
        study_name=family, storage=storage, load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=startup),
    )
    remaining = n_trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    return study


def final_params(family, study, space=None, neural=None) -> dict:
    """The best trial's settings, ready for the final refit. Networks are
    refitted for the average of their best epochs on the folds."""
    best = study.best_trial
    params = suggest_params(family, optuna.trial.FixedTrial(best.params), space)
    if family in (NEURAL if neural is None else neural):
        params["epochs"] = max(1, int(round(np.mean(best.user_attrs["best_epochs"]))))
    return params
