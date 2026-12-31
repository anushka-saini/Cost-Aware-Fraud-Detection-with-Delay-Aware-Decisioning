"""Build the feature groups that IEEE-CIS model v2 tries on top of v1's features.

Reads the raw labelled files, builds each group in ``model_v2.feature_groups``
(configs/ieee_cis.yaml) from earlier rows only, and checks two things before
writing anything:

* the rows line up with v1's feature file (same timestamps, amounts, labels);
* no feature uses later rows: rebuilt on the first 200,000 rows, every value
  equals the full build.

Writes data/processed/ieee_cis_card_features.parquet (not in git: built from
the rows), models/runs/ieee_cis/v2/feature_groups.json, and the summary
section model_v2_features of results/ieee_cis/metrics.json.

    python scripts/build_ieee_cis_card_features.py
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import pandas as pd

from fraud import card_features as cf
from fraud.adapters import adapter_for
from fraud.pipeline.config import load_config
from fraud.results import record

SOURCE = "scripts/build_ieee_cis_card_features.py"
OUT = "data/processed/ieee_cis_card_features.parquet"
PREFIX_ROWS = 200_000


def largest_prefix_difference(full: pd.DataFrame, prefix: pd.DataFrame) -> dict:
    head = full.iloc[: len(prefix)]
    worst = {}
    for column in prefix.columns:
        a, b = head[column].to_numpy(dtype=np.float64), prefix[column].to_numpy(dtype=np.float64)
        same_missing = np.array_equal(np.isnan(a), np.isnan(b))
        both = ~np.isnan(a) & ~np.isnan(b)
        difference = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        if not same_missing or difference > 1e-6:
            worst[column] = {"same_missing": same_missing, "largest_difference": difference}
    return worst


def main():
    started = time.time()
    config = load_config("ieee_cis")
    spec = config["model_v2"]["feature_groups"]
    raw = adapter_for(config).load_raw()
    print(f"raw: {len(raw):,} rows, {raw.shape[1]} columns", flush=True)
    if not raw["TransactionDT"].is_monotonic_increasing:
        raise SystemExit("the raw rows are not in time order")

    v1 = pd.read_parquet(config.resolve(config["data"]["features"]), columns=["timestamp", "amount", "label"])
    lined_up = (np.array_equal(v1["timestamp"].to_numpy(), raw["TransactionDT"].to_numpy())
                and np.array_equal(v1["amount"].to_numpy(), raw["TransactionAmt"].to_numpy())
                and np.array_equal(v1["label"].to_numpy(), raw["isFraud"].to_numpy()))
    if not lined_up:
        raise SystemExit("the raw rows do not line up with v1's feature file")
    del v1

    day = (raw["TransactionDT"] // 86400).astype("int64")
    selection_rows = cf.day_mask(day, spec["c_and_v"]["chosen_on"])
    v_all = [c for c in raw.columns if c.startswith("V") and c[1:].isdigit()]
    v_reduction = cf.reduce_v_columns(raw.loc[selection_rows], v_all, spec["c_and_v"]["v_correlation_limit"])
    print(f"V columns: {v_reduction['n_columns']} in {v_reduction['n_groups']} missing-value groups, "
          f"{v_reduction['n_kept']} kept", flush=True)
    dropped = [c for c in v_all if c not in v_reduction["kept"]]
    raw = raw.drop(columns=dropped)
    gc.collect()

    known_days = cf.day_mask(day, config["model_v2"]["protocol"]["final_train"])
    card = cf.card_id(raw["card1"], raw["addr1"], day, raw["D1"])
    separation = cf.card_id_separation(card[known_days], raw.loc[known_days, "isFraud"])
    print(f"card ID on days 1-121: {separation['n_cards']:,} cards", flush=True)

    features, group_of, rankings = cf.build_groups(raw, spec, v_reduction["kept"])
    print(f"built {features.shape[1]} columns in {time.time() - started:.0f} s", flush=True)

    # The prefix reuses the codes ranked on days 1-60, as a model in production would.
    prefix, _, _ = cf.build_groups(raw.iloc[:PREFIX_ROWS], spec, v_reduction["kept"], rankings)
    uses_later_rows = largest_prefix_difference(features, prefix)
    if uses_later_rows:
        raise SystemExit(f"features that change when later rows are added: {sorted(uses_later_rows)}")
    del prefix

    out = config.resolve(OUT)
    features.to_parquet(out, index=False)
    runs = config.resolve("models/runs/ieee_cis/v2")
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "feature_groups.json").write_text(json.dumps(group_of, indent=2), encoding="utf-8")

    by_group: dict[str, list[str]] = {}
    for column, group in group_of.items():
        by_group.setdefault(group, []).append(column)
    record("model_v2_features", {
        "model": config["model_v2"]["registry_version"],
        "n_rows": int(len(features)),
        "lined_up_with_v1_features": True,
        "prefix_check": {"rows": PREFIX_ROWS, "columns_that_use_later_rows": []},
        "card_identity_separation_days_1_121": separation,
        "v_reduction": {k: v_reduction[k] for k in ("n_columns", "n_groups", "n_kept", "kept")},
        "columns_by_group": by_group,
        "seconds": round(time.time() - started, 1),
    }, SOURCE, dataset="ieee_cis")
    print(f"wrote {out} and the model_v2_features section in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
