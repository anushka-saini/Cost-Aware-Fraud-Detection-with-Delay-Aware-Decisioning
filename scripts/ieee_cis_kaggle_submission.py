"""Write a Kaggle submission for IEEE-CIS model v2: the independent check.

Retrains v2 (the chosen features, settings, seeds and blend) on every labelled
day (1-182) and scores Kaggle's own unlabelled test file. The features are
built exactly as for the labelled rows, from earlier rows only: the test rows
come after day 182, and their labels are unknown, so they never count as
matured labels. Kaggle scores submissions by ROC-AUC, which depends only on
the order of the scores, so the blend is a rank average within the test file
and no calibration is needed.

Needs data/raw/ieee_cis/test_transaction.csv and test_identity.csv (Kaggle's
competition page, Data tab). Writes .notes/ieee_submission.csv
(TransactionID,isFraud). Not in git: it is built from the data.

    python scripts/ieee_cis_kaggle_submission.py
    python scripts/ieee_cis_kaggle_submission.py --stand-in   # check the code without Kaggle's files

With --stand-in, days 1-121 play the labelled data and days 122-151 the test
file, so days 152-182 are not touched; nothing is written.

To fit in 8 GB, the features are built in a separate process and saved under
models/runs/ieee_cis/v2/kaggle/ (not in git), and each seed's test scores are
saved there as it finishes, so a run that is stopped picks up where it left off.
"""

from __future__ import annotations

import copy
import gc
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fraud import card_features as cf
from fraud.adapters import adapter_for
from fraud.card_model_data import runs_dir
from fraud.evaluation import roc_auc
from fraud.generic_features import build_features, fit_encoders
from fraud.models import predict_fraud_proba
from fraud.pipeline.config import DatasetConfig, load_config
from fraud.results import load_metrics
from fraud.tuning import build_model

BOOSTERS = ["lightgbm", "xgboost", "catboost"]
STAND_IN_LABELLED = (1, 121)
STAND_IN_TEST = (122, 151)


def with_raw_files(config: DatasetConfig, files: dict) -> DatasetConfig:
    raw = copy.deepcopy(config.raw)
    raw["data"]["raw"] = files
    return DatasetConfig(name=config.name, raw=raw, path=config.path)


def without_unused_v(frame: pd.DataFrame, kept_v: list[str]) -> pd.DataFrame:
    unused = [c for c in frame.columns if c.startswith("V") and c[1:].isdigit() and c not in kept_v]
    return frame.drop(columns=unused)


def labelled_and_test(config, stand_in: bool, kept_v: list[str]) -> tuple[pd.DataFrame, int]:
    """The labelled rows followed by the test rows, in time order, and the number of labelled rows."""
    labelled = without_unused_v(adapter_for(config).load_raw(), kept_v)
    gc.collect()
    if stand_in:
        day = labelled["TransactionDT"] // 86400
        test = labelled[(day >= STAND_IN_TEST[0]) & (day <= STAND_IN_TEST[1])].copy()
        labelled = labelled[day <= STAND_IN_LABELLED[1]].copy()
        test["true_label"] = test["isFraud"]
        test["isFraud"] = np.nan
    else:
        files = config["model_v2"]["protocol"]["kaggle_test_files"]
        missing = [p for p in files.values() if not config.resolve(p).exists()]
        if missing:
            raise SystemExit(f"Kaggle's test files are missing: {missing}. Download them from the competition's Data tab.")
        test = without_unused_v(adapter_for(with_raw_files(config, files)).load_raw(), kept_v)
        test["isFraud"] = np.nan
    n_labelled = len(labelled)
    rows = pd.concat([labelled, test], ignore_index=True)
    del labelled, test
    gc.collect()
    if not rows["TransactionDT"].is_monotonic_increasing:
        raise SystemExit("the rows are not in time order")
    return rows, n_labelled


def build(config, stand_in: bool, out_dir) -> None:
    """Builds every row's model inputs and saves them, with the IDs, labels and which rows are test rows."""
    v2 = config["model_v2"]
    tuned = json.loads((runs_dir(config) / "tuned_settings.json").read_text(encoding="utf-8"))
    kept_v = load_metrics("ieee_cis")["model_v2_features"]["v_reduction"]["kept"]

    rows, n_labelled = labelled_and_test(config, stand_in, kept_v)
    print(f"{n_labelled:,} labelled rows and {len(rows) - n_labelled:,} test rows", flush=True)

    card_features, _, _ = cf.build_groups(rows, v2["feature_groups"], kept_v)
    true_label = rows.pop("true_label") if "true_label" in rows else None
    adapter = adapter_for(config)
    standard = adapter.to_standard(rows.assign(isFraud=rows["isFraud"].fillna(0)))
    transaction_ids = rows["TransactionID"].to_numpy()
    del rows
    gc.collect()
    spec = config["features"]
    fit_rows = standard["day"].isin(config.days(spec.get("encode_fit_period", "train"))).to_numpy()
    v1_style = build_features(standard, fit_encoders(standard, fit_rows, spec), spec)
    labels = standard["label"].to_numpy()
    del standard
    gc.collect()

    frame = pd.concat([v1_style, card_features], axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated()]
    X = frame[tuned["features"]].astype("float32")
    del frame, v1_style, card_features
    gc.collect()
    X["TransactionID"] = transaction_ids
    X["label"] = labels.astype("float32")
    X["is_test"] = np.arange(len(X)) >= n_labelled
    if true_label is not None:
        X["true_label"] = np.concatenate([np.full(n_labelled, np.nan), true_label.to_numpy(dtype="float64")])
    out_dir.mkdir(parents=True, exist_ok=True)
    X.to_parquet(out_dir / "features.parquet", index=False)
    print(f"saved the inputs to {out_dir / 'features.parquet'}", flush=True)


def main():
    stand_in = "--stand-in" in sys.argv[1:]
    config = load_config("ieee_cis")
    v2 = config["model_v2"]
    runs = runs_dir(config)
    out_dir = runs / "kaggle" / ("stand_in" if stand_in else "test")
    if "--build" in sys.argv[1:]:
        build(config, stand_in, out_dir)
        return
    if not (out_dir / "features.parquet").exists():
        extra = ["--stand-in"] if stand_in else []
        subprocess.run([sys.executable, __file__, "--build", *extra], check=True)

    tuned = json.loads((runs / "tuned_settings.json").read_text(encoding="utf-8"))
    X = pd.read_parquet(out_dir / "features.parquet")
    is_test = X.pop("is_test").to_numpy()
    transaction_ids = X.pop("TransactionID").to_numpy()[is_test]
    labels = X.pop("label").to_numpy()
    true_label = X.pop("true_label").to_numpy()[is_test] if "true_label" in X else None
    X_labelled, y_labelled = X.loc[~is_test, tuned["features"]], labels[~is_test].astype("int64")
    X_test = X.loc[is_test, tuned["features"]]
    del X
    gc.collect()
    print(f"{len(X_labelled):,} labelled rows and {len(X_test):,} test rows", flush=True)

    weights = tuned["blend_weights"] if tuned["proposed"] == "blend" else {tuned["proposed"]: 1.0}
    submission = np.zeros(len(X_test))
    for family, weight in weights.items():
        if weight == 0:
            continue
        by_seed = []
        for seed in v2["models"][family]["final_seeds"]:
            saved = out_dir / f"{family}_seed_{seed}.npy"
            if not saved.exists():
                model = build_model(family, tuned["settings"][family], seed).fit(X_labelled, y_labelled)
                np.save(saved, predict_fraud_proba(model, X_test))
                del model
                gc.collect()
                print(f"  {family} seed {seed} done", flush=True)
            by_seed.append(np.load(saved))
        scores = np.mean(by_seed, axis=0)
        submission += weight * (rankdata(scores) / len(scores) if len(weights) > 1 else scores)
        gc.collect()

    if stand_in:
        check = roc_auc(true_label, submission)
        print(f"stand-in check: ROC-AUC on days {STAND_IN_TEST[0]}-{STAND_IN_TEST[1]} {check:.4f} (nothing written)")
        return
    out = config.resolve(v2["protocol"]["kaggle_submission"])
    pd.DataFrame({"TransactionID": transaction_ids, "isFraud": submission}).to_csv(out, index=False)
    print(f"wrote {out} ({len(X_test):,} rows)")


if __name__ == "__main__":
    main()
