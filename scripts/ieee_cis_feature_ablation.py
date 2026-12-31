"""Which feature groups IEEE-CIS model v2 keeps, chosen on the monthly folds.

Starts from v1's 104 features and adds the groups in
``model_v2.feature_groups.order`` one at a time. Each candidate is scored with
one fixed LightGBM setting (three seeds, averaged) on both validation months
(days 61-91 and 92-121, each model trained on the earlier days). A group is
kept only if the pooled validation PR-AUC with it is significantly higher than
without it (paired bootstrap, 95%). Days 122-182 are not loaded.

Writes the section model_v2_feature_ablation of results/ieee_cis/metrics.json
and models/runs/ieee_cis/v2/chosen_features.json.

    python scripts/ieee_cis_feature_ablation.py
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np
from lightgbm import LGBMClassifier

from fraud.card_model_data import feature_groups, load_frame, monthly_folds, runs_dir, v1_features
from fraud.evaluation import paired_bootstrap_difference, pr_auc_with_ci, roc_auc_with_ci
from fraud.pipeline.config import load_config
from fraud.pipeline.context import dataset_settings
from fraud.results import record

SOURCE = "scripts/ieee_cis_feature_ablation.py"
LAST_SELECTION_DAY = 121


def validation_scores(frame, columns, folds, params, seeds) -> tuple[np.ndarray, np.ndarray]:
    """Labels and seed-averaged scores of both validation months, one after the other."""
    labels, scores = [], []
    X = frame[columns]
    y = frame["label"].to_numpy()
    for train, validate in folds:
        by_seed = []
        for seed in seeds:
            model = LGBMClassifier(random_state=seed, **params)
            model.fit(X[train], y[train])
            by_seed.append(model.predict_proba(X[validate])[:, 1])
        labels.append(y[validate])
        scores.append(np.mean(by_seed, axis=0))
    return np.concatenate(labels), np.concatenate(scores)


def summary(y, scores, n_features: int, minutes: float) -> dict:
    return {"pr_auc": pr_auc_with_ci(y, scores), "roc_auc": roc_auc_with_ci(y, scores),
            "n_features": n_features, "minutes": round(minutes, 1)}


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    spec = config["model_v2"]["feature_groups"]
    model = spec["ablation_model"]
    groups = feature_groups(config)
    base = v1_features(config)
    every_column = base + [c for group in spec["order"] for c in groups.get(group, [])]
    frame = load_frame(config, every_column)
    frame = frame[frame["day"] <= LAST_SELECTION_DAY].reset_index(drop=True)
    folds = monthly_folds(config, frame["day"])
    print(f"{len(frame):,} rows (days 1-{LAST_SELECTION_DAY}), {len(every_column)} columns", flush=True)

    started = time.time()
    y, current_scores = validation_scores(frame, base, folds, model["params"], model["seeds"])
    rows = [{"group": "v1 features", "added": "v1's 104 features (card ID card1 + addr1 + first day)",
             **summary(y, current_scores, len(base), (time.time() - started) / 60), "kept": True}]
    print(f"v1 features: PR-AUC {rows[0]['pr_auc']['pr_auc']:.4f}", flush=True)
    kept_columns = list(base)

    for group in spec["order"]:
        new_columns = groups.get(group, [])
        if not new_columns:
            rows.append({"group": group, "added": "no new columns: v1 already uses this card ID", "kept": True})
            print(f"{group}: no new columns", flush=True)
            continue
        started = time.time()
        candidate = kept_columns + new_columns
        y_candidate, scores = validation_scores(frame, candidate, folds, model["params"], model["seeds"])
        assert np.array_equal(y, y_candidate)
        difference = paired_bootstrap_difference(y, scores, current_scores)
        keep = bool(difference["significant"] and difference["difference"] > 0)
        rows.append({"group": group, "added": f"{len(new_columns)} columns", "columns": new_columns,
                     **summary(y, scores, len(candidate), (time.time() - started) / 60),
                     "pr_auc_difference_vs_without": difference, "kept": keep})
        print(f"{group}: PR-AUC {rows[-1]['pr_auc']['pr_auc']:.4f}, difference {difference['difference']:+.4f} "
              f"[{difference['ci_low']:+.4f}, {difference['ci_high']:+.4f}], kept {keep}", flush=True)
        if keep:
            kept_columns = candidate
            current_scores = scores
        gc.collect()

    validation_days = [[int(frame.loc[v, "day"].min()), int(frame.loc[v, "day"].max())] for _, v in folds]
    payload = {
        "model": config["model_v2"]["registry_version"],
        "rule": ("a group is kept only if the pooled PR-AUC of both validation months with it is significantly "
                 "higher than without it (paired bootstrap, 95%); groups are tried in the configured order"),
        "validation_days": validation_days,
        "n_validation_rows": int(len(y)),
        "n_validation_fraud": int(y.sum()),
        "ablation_model": model,
        "rows": rows,
        "kept_groups": [r["group"] for r in rows if r["kept"]],
        "n_features_chosen": len(kept_columns),
    }
    record("model_v2_feature_ablation", payload, SOURCE, dataset="ieee_cis")
    (runs_dir(config) / "chosen_features.json").write_text(json.dumps(kept_columns, indent=2), encoding="utf-8")
    print(f"chosen: {len(kept_columns)} features")


if __name__ == "__main__":
    main()
