"""Check how IEEE-CIS model v2 holds up if fraud labels arrive later than 30 days.

v2's matured-label inputs count a card's earlier frauds once their labels are
30 days old. If labels took longer, fewer would be known when a transaction is
scored. This rebuilds those three inputs with longer delays on days 152-182,
keeps every other input and the trained model as they are, and scores again.
Nothing is chosen from these results; they are a sensitivity check.

    python scripts/ieee_cis_label_delay_check.py
"""

from __future__ import annotations

import gc
import json

import joblib
import numpy as np
import pandas as pd

from fraud import card_features as cf
from fraud.card_model_data import CardModel, load_frame, period_mask, runs_dir
from fraud.evaluation import paired_bootstrap_difference, pr_auc_with_ci
from fraud.pipeline.config import load_config
from fraud.pipeline.context import dataset_settings
from fraud.results import record

SOURCE = "scripts/ieee_cis_label_delay_check.py"
DELAYS = [30, 45, 60, 90]
BOOSTERS = ["lightgbm", "xgboost", "catboost"]
RAW_COLUMNS = ["TransactionDT", "TransactionAmt", "isFraud", "card1", "addr1", "D1"]


def matured_columns(raw: pd.DataFrame, delay_days: int) -> pd.DataFrame:
    """The matured-label inputs exactly as the feature build makes them, for another delay."""
    day = (raw["TransactionDT"] // 86400).astype("int64")
    card = cf.card_id(raw["card1"], raw["addr1"], day, raw["D1"])
    matured = cf.matured_labels(card, day, raw["isFraud"], delay_days)
    share = matured["card_matured_frauds"] / matured["card_matured_rows"].where(matured["card_matured_rows"] > 0)
    return matured.assign(card_matured_fraud_share=share)


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    v2 = config["model_v2"]
    runs = runs_dir(config)
    tuned = json.loads((runs / "tuned_settings.json").read_text(encoding="utf-8"))
    blend = joblib.load(runs / "blend.joblib")
    features = tuned["features"]
    frame = load_frame(config, features)
    test = period_mask(frame["day"], v2["protocol"]["test"])
    rows = frame.loc[test].reset_index(drop=True)
    y = rows["label"].to_numpy()
    del frame
    gc.collect()

    raw_path = config.resolve(config["data"]["raw"]["transactions"])
    raw = pd.read_csv(raw_path, usecols=RAW_COLUMNS)
    if not np.array_equal(raw.loc[test, "isFraud"].to_numpy(), y):
        raise SystemExit("the raw rows do not line up with the feature file")

    members = {family: joblib.load(runs / f"{family}.joblib")["models"] for family in BOOSTERS}
    weights = tuned["blend_weights"] if tuned["proposed"] == "blend" else {tuned["proposed"]: 1.0}
    model = CardModel(members, features, weights, blend["references"])

    scores = {}
    known = {}
    for delay in DELAYS:
        matured = matured_columns(raw, delay).loc[test].reset_index(drop=True)
        shifted = rows.copy()
        for column in matured.columns:
            if column in features:
                shifted[column] = matured[column].astype("float32")
        if delay == v2["feature_groups"]["matured_labels"]["delay_days"]:
            same = np.allclose(shifted[matured.columns].to_numpy(dtype="float64"),
                               rows[matured.columns].to_numpy(dtype="float64"), equal_nan=True)
            if not same:
                raise SystemExit("the 30-day rebuild does not match the feature file")
        scores[delay] = model.raw_scores(shifted)
        known[delay] = float((matured["card_matured_rows"] > 0).mean())
        print(f"delay {delay} days: PR-AUC {pr_auc_with_ci(y, scores[delay])['pr_auc']:.4f}", flush=True)
        del shifted
        gc.collect()

    base = v2["feature_groups"]["matured_labels"]["delay_days"]
    results = []
    for delay in DELAYS:
        entry = {"delay_days": delay, "pr_auc": pr_auc_with_ci(y, scores[delay]),
                 "share_of_rows_with_a_matured_label": known[delay]}
        if delay != base:
            entry["pr_auc_minus_30_days"] = paired_bootstrap_difference(y, scores[delay], scores[base])
        results.append(entry)
    record("model_v2_label_delay", {
        "model": v2["registry_version"],
        "days": v2["protocol"]["test"]["range"],
        "trained_with_delay_days": base,
        "note": "only the three matured-label inputs change; the model and every other input stay as trained",
        "delays": results,
    }, SOURCE, dataset="ieee_cis")


if __name__ == "__main__":
    main()
