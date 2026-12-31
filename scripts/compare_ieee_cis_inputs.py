"""Which card ID, and what would Vesta's C and V columns add? Tune period only.

Two comparisons on IEEE-CIS, each with one fixed LightGBM setting trained on
the train period and scored on the tune period (days 92-121). The test period
is never loaded.

1. The card ID used for the card history and the shared-entity counts:
   the config's stand-in (card1-card6 + addr1) against card1 + addr1 + the
   card's first day (day - D1).
2. With the better card ID: the approved features against the same features
   plus C1-C14 and V1-V339. This is a side note only; the tested model
   leaves C and V out because their windows are not documented.

Each model is fitted with the three selection seeds; the scores are their
average. PR-AUC and ROC-AUC have bootstrap intervals, and the difference
between two models is a paired bootstrap over the tune rows. Results go to
results/ieee_cis/metrics.json, section tune_input_comparisons.

    python scripts/compare_ieee_cis_inputs.py
"""

from __future__ import annotations

import copy
import gc
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from fraud.adapters import adapter_for
from fraud.evaluation import paired_bootstrap_difference, pr_auc_with_ci, roc_auc_with_ci
from fraud.generic_features import build_features, fit_encoders
from fraud.pipeline.config import DatasetConfig, load_config
from fraud.pipeline.context import dataset_settings
from fraud.results import record

SOURCE = "scripts/compare_ieee_cis_inputs.py"
CARD_IDS = {
    "card_columns_and_address": {"sender_id_from": ["card1", "card2", "card3", "card4", "card5", "card6", "addr1"]},
    "card1_address_and_first_day": {"sender_id_from": ["card1", "addr1"], "sender_first_day_from": "D1"},
}
LIGHTGBM = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5, "verbose": -1}


def variant(config: DatasetConfig, card_id: dict, with_c_and_v: bool) -> DatasetConfig:
    raw = copy.deepcopy(config.raw)
    raw["adapter"] = {k: v for k, v in raw["adapter"].items() if k not in ("sender_id_from", "sender_first_day_from")}
    raw["adapter"].update(card_id)
    if with_c_and_v:
        excluded = raw["features"]["passthrough_exclude"]
        raw["features"]["passthrough_exclude"] = [p for p in excluded if p not in ("C[0-9]*", "V[0-9]*")]
    return DatasetConfig(name=config.name, raw=raw, path=config.path)


def train_and_tune_features(config: DatasetConfig):
    """Features for the train and tune rows, built from earlier rows only."""
    standard = adapter_for(config).load_standard()
    keep_days = config.days("train") + config.days("tune")
    standard = standard[standard["day"].isin(keep_days)].reset_index(drop=True)
    spec = config["features"]
    train = standard["day"].isin(config.days("train")).to_numpy()
    encoders = fit_encoders(standard, train, spec)
    features = build_features(standard, encoders, spec).astype("float32")
    labels = standard["label"].to_numpy()
    n_cards = int(standard.loc[train, "sender_id"].nunique())
    return features, labels, train, n_cards


def tune_scores(config: DatasetConfig) -> dict:
    start = time.time()
    features, labels, train, n_cards = train_and_tune_features(config)
    tune = ~train
    scores = []
    for seed in config["seeds"]["selection"]:
        model = LGBMClassifier(random_state=seed, **LIGHTGBM)
        model.fit(features[train], labels[train])
        scores.append(model.predict_proba(features[tune])[:, 1])
    out = {"scores": np.mean(scores, axis=0), "y": labels[tune], "n_features": features.shape[1],
           "distinct_cards_in_train": n_cards, "minutes": (time.time() - start) / 60}
    del features
    gc.collect()
    return out


def summary(run: dict) -> dict:
    return {"pr_auc": pr_auc_with_ci(run["y"], run["scores"]), "roc_auc": roc_auc_with_ci(run["y"], run["scores"]),
            "n_features": run["n_features"], "distinct_cards_in_train": run["distinct_cards_in_train"],
            "minutes": run["minutes"]}


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        compare(config)


def compare(config: DatasetConfig):
    runs = {}
    for name, card_id in CARD_IDS.items():
        print(f"card ID {name} ...", flush=True)
        runs[name] = tune_scores(variant(config, card_id, with_c_and_v=False))
        print(f"  PR-AUC {summary(runs[name])['pr_auc']['pr_auc']:.4f}", flush=True)

    current, first_day = runs["card_columns_and_address"], runs["card1_address_and_first_day"]
    assert np.array_equal(current["y"], first_day["y"])
    card_difference = paired_bootstrap_difference(current["y"], first_day["scores"], current["scores"])
    better = "card1_address_and_first_day" if card_difference["difference"] > 0 else "card_columns_and_address"

    print(f"C and V columns, with card ID {better} ...", flush=True)
    with_c_and_v = tune_scores(variant(config, CARD_IDS[better], with_c_and_v=True))
    c_and_v_difference = paired_bootstrap_difference(runs[better]["y"], with_c_and_v["scores"], runs[better]["scores"])

    payload = {
        "period": "tune", "days": [min(config.days("tune")), max(config.days("tune"))],
        "trained_on": "train", "seeds": config["seeds"]["selection"], "lightgbm": LIGHTGBM,
        "card_id": {
            "definitions": CARD_IDS,
            "results": {name: summary(run) for name, run in runs.items()},
            "pr_auc_difference_first_day_minus_columns": card_difference,
            "chosen": better,
            "rule": "the card ID with the higher tune-period PR-AUC is used",
        },
        "c_and_v_columns": {
            "card_id": better,
            "without": summary(runs[better]),
            "with": summary(with_c_and_v),
            "pr_auc_difference_with_minus_without": c_and_v_difference,
            "note": "side note only: the tested model leaves C1-C14 and V1-V339 out",
        },
    }
    record("tune_input_comparisons", payload, SOURCE, dataset="ieee_cis")
    print(pd.Series({"chosen card ID": better,
                     "PR-AUC difference (first day - columns)": card_difference["difference"],
                     "PR-AUC difference (with C and V - without)": c_and_v_difference["difference"]}).to_string())


if __name__ == "__main__":
    main()
