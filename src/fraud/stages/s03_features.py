"""03 Features: what inputs, built only from the past?

PaySim keeps the models v1-v3 formulas (``fraud.features``); other datasets use
``fraud.generic_features`` on the standard schema. Either way this stage
writes the feature table and runs three leakage checks:

1. **Prefix rebuild.** Build the features on the first rows only and compare
   with the full build. A feature that uses later transactions changes on the
   prefix's last rows. (PaySim's model v1 hourly totals are included in the check
   on purpose: they do use later rows, and the check catches them.)
2. **Batch vs online** (PaySim): the serving path, given a recipient's earlier
   transactions, must give the same values as the batch table.
3. **Too good to be true**: any single input whose PR-AUC on the training
   period is above ``features.leakage.single_feature_alert`` is flagged.

For PaySim it also rebuilds the whole table from the raw CSV and checks it
against the cached table models v1-v3 trained on (the record's feature_verification).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.adapters import adapter_for
from fraud.evaluation import pr_auc
from fraud.pipeline.config import display_path
from fraud.pipeline.dataset import feature_columns, load_frame, processed_path, save_feature_list
from fraud.pipeline.report import fmt, table

TITLE = "Features"
QUESTION = "What inputs, built only from the past?"
SECTIONS = ["data", "features", "periods", "adapter", "columns"]
UPSTREAM = ["audit", "splits"]


def files(ctx):
    paths = adapter_for(ctx.config).raw_files()
    if ctx.config["features"]["builder"] == "paysim":
        paths.append(processed_path(ctx.config))
    return paths


def _equal(a: np.ndarray, b: np.ndarray, rtol=1e-9, atol=1e-6) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.isclose(a, b, rtol=rtol, atol=atol) | (np.isnan(a) & np.isnan(b))


def single_feature_scan(X: pd.DataFrame, y: np.ndarray, alert: float) -> list[dict]:
    rows = []
    for column in X.columns:
        values = X[column].to_numpy(dtype=np.float64)
        filled = np.where(np.isnan(values), np.nanmin(values) - 1 if np.isfinite(values).any() else 0, values)
        if np.unique(filled).size < 2:
            score = float(np.mean(y))
        else:
            score = max(pr_auc(y, filled), pr_auc(y, -filled))
        rows.append({"feature": column, "train_pr_auc_alone": score, "flagged": bool(score > alert)})
    return rows


def describe_columns(X: pd.DataFrame, groups: dict, labels: dict, scan: list[dict]) -> list[dict]:
    by = {r["feature"]: r for r in scan}
    return [{"feature": c, "group": groups.get(c, ""), "meaning": labels.get(c, ""),
             "missing_share": float(X[c].isna().mean()), "train_pr_auc_alone": by[c]["train_pr_auc_alone"],
             "flagged": by[c]["flagged"]} for c in X.columns]


# ---------------------------------------------------------------------------
# PaySim (models v1-v3 formulas)
# ---------------------------------------------------------------------------

def run_paysim(ctx):
    from fraud.data import load_raw
    from fraud.features import (
        BALANCE,
        DESTINATION_HISTORY,
        LEGACY_HOURLY,
        ORIGINAL_FEATURES,
        RECIPIENT_PROFILE,
        TIME_OF_DAY,
        TYPE_COLUMNS,
        build_feature_frame,
        compute_online_features,
    )
    from fraud.serving import FEATURE_EXPLANATIONS

    config = ctx.config
    leak = config["features"]["leakage"]
    raw = load_raw(config.resolve(config["data"]["raw"]))
    ctx.log(f"raw: {len(raw):,} rows; rebuilding every feature")
    built = build_feature_frame(raw)

    # 0. The full rebuild against the cached table (the models v1-v3 check).
    cache = processed_path(config)
    verification, all_ok = {}, True
    for column in [*ORIGINAL_FEATURES, "day_bucket", "isFraud", "step"]:
        cached = pd.read_parquet(cache, columns=[column])[column].to_numpy()
        fresh = built[column].to_numpy()
        a, b = np.asarray(cached, dtype=np.float64), np.asarray(fresh, dtype=np.float64)
        match = np.isclose(a, b, rtol=1e-9, atol=1e-6)
        verification[column] = {"share_matching": float(match.mean()), "max_abs_difference": float(np.abs(a - b).max())}
        all_ok &= bool(match.all())
    ctx.log(f"cache vs rebuild: {'all columns match' if all_ok else 'MISMATCH'}")

    # 1. Prefix rebuild: first N rows only.
    n = int(leak["prefix_rows"])
    prefix = build_feature_frame(raw.iloc[:n])
    checked = [*ORIGINAL_FEATURES, *TIME_OF_DAY, *RECIPIENT_PROFILE]
    prefix_rows = []
    for column in dict.fromkeys(checked):
        same = _equal(prefix[column].to_numpy(), built[column].to_numpy()[:n])
        prefix_rows.append({"feature": column, "rows_changed": int((~same).sum()),
                            "uses_later_rows": bool((~same).any()), "in_model": column in feature_columns(config)})
    ctx.log("prefix rebuild: features that use later rows: "
            + (", ".join(r["feature"] for r in prefix_rows if r["uses_later_rows"]) or "none"))

    # 2. Batch vs online on a sample of rows from the analysis days.
    rng = np.random.default_rng(config.search_seed)
    in_days = np.flatnonzero(built["day_bucket"].isin(config.all_days).to_numpy())
    sample = np.sort(rng.choice(in_days, size=int(leak["online_sample"]), replace=False))
    wanted = set(raw.loc[sample, "nameDest"])
    history = raw[raw["nameDest"].isin(wanted)][["nameDest", "step", "amount", "type"]]
    groups = {k: g for k, g in history.groupby("nameDest", sort=False)}
    online_columns = [*DESTINATION_HISTORY, *BALANCE, *TIME_OF_DAY, *TYPE_COLUMNS, "amount", *RECIPIENT_PROFILE]
    worst, mismatched_rows = 0.0, 0
    for i in sample:
        row = raw.loc[i]
        earlier = groups[row["nameDest"]]
        earlier = earlier[earlier.index < i]
        f = compute_online_features(step=int(row["step"]), type=row["type"], amount=float(row["amount"]),
                                    old_balance_origin=row["oldbalanceOrg"], new_balance_origin=row["newbalanceOrig"],
                                    old_balance_destination=row["oldbalanceDest"], new_balance_destination=row["newbalanceDest"],
                                    history_steps=earlier["step"].tolist(), history_amounts=earlier["amount"].tolist(),
                                    history_types=earlier["type"].tolist())
        diffs = [abs(float(f[c]) - float(built.at[i, c])) for c in online_columns]
        worst = max(worst, max(diffs))
        mismatched_rows += int(max(diffs) > 1e-6)
    ctx.log(f"batch vs online on {len(sample)} rows: largest difference {worst:.3g}")

    # 3. Single-feature scan on the training period.
    model_features = feature_columns(config)
    train = built[built["day_bucket"].isin(config.days("train"))]
    scan = single_feature_scan(train[model_features], train["isFraud"].to_numpy(), float(leak["single_feature_alert"]))
    group_of = {**{c: "recipient history" for c in DESTINATION_HISTORY}, **{c: "balances" for c in BALANCE},
                **{c: "time of day" for c in TIME_OF_DAY}, **{c: "type" for c in TYPE_COLUMNS}, "amount": "amount",
                **{c: "recipient profile" for c in RECIPIENT_PROFILE}, **{c: "hourly totals (model v1, leaky)" for c in LEGACY_HOURLY}}
    table_rows = describe_columns(train[model_features], group_of, FEATURE_EXPLANATIONS, scan)

    payload = {
        "builder": "paysim (fraud.features)", "feature_set": config["features"]["set"], "features": model_features,
        "cache_verification": {"n_rows": int(len(built)), "all_match": bool(all_ok), "columns": verification},
        "prefix_rebuild": {"prefix_rows": n, "features": prefix_rows,
                           "model_features_using_later_rows": [r["feature"] for r in prefix_rows
                                                               if r["uses_later_rows"] and r["in_model"]]},
        "batch_vs_online": {"rows_checked": int(len(sample)), "largest_difference": worst,
                            "rows_differing_by_more_than_1e-6": mismatched_rows, "columns": online_columns},
        "single_feature_scan": {"period": "train", "alert_above": float(leak["single_feature_alert"]), "features": scan},
        "feature_table": table_rows,
    }
    ctx.record("features", payload)
    save_feature_list(config, {"features": model_features, "builder": "paysim", "groups": group_of})
    reproduction = None
    if config.frozen:
        from fraud.pipeline.reproduce import compare
        reproduction = {"feature_verification": compare(ctx.legacy_record()["feature_verification"],
                                                        payload["cache_verification"])}
        ctx.record("reproduction_03", reproduction)
    write_report(ctx, payload)
    return {"features": len(model_features), "leaky_model_features": payload["prefix_rebuild"]["model_features_using_later_rows"],
            "reproduction": reproduction}


# ---------------------------------------------------------------------------
# Any other dataset
# ---------------------------------------------------------------------------

def run_generic(ctx):
    from fraud.generic_features import build_features, feature_groups, fit_encoders

    config = ctx.config
    spec = config["features"]
    leak = spec["leakage"]
    standard = adapter_for(config).load_standard()
    standard = standard[standard["day"].isin(config.all_days)].reset_index(drop=True)
    fit_mask = standard["day"].isin(config.days(spec.get("encode_fit_period", "train"))).to_numpy()
    encoders = fit_encoders(standard, fit_mask, spec)
    features = build_features(standard, encoders, spec)
    model_features = list(features.columns)
    groups = feature_groups(model_features)
    ctx.log(f"{len(model_features)} features for {len(features):,} rows")

    # Prefix rebuild with the same encoders: rows before the cut must not change.
    n = min(int(leak["prefix_rows"]), len(standard) - 1)
    prefix = build_features(standard.iloc[:n], encoders, spec)
    prefix_rows = []
    for column in model_features:
        same = _equal(prefix[column].to_numpy(), features[column].to_numpy()[:n])
        prefix_rows.append({"feature": column, "rows_changed": int((~same).sum()), "uses_later_rows": bool((~same).any()),
                            "in_model": True})
    leaky = [r["feature"] for r in prefix_rows if r["uses_later_rows"]]
    if leaky:
        raise SystemExit(f"Features use later transactions: {leaky}. Fix them before modelling.")

    train = fit_mask
    scan = single_feature_scan(features[train], standard.loc[train, "label"].to_numpy(), float(leak["single_feature_alert"]))
    labels = {c: g.replace("_", " ") for c, g in groups.items()}
    table_rows = describe_columns(features[train], groups, labels, scan)

    out = pd.concat([standard[["timestamp", "day", "label"]].rename(columns={"day": config.day_column,
                                                                             "label": config.label_column}),
                     standard[[c for c in ("type",) if c in standard]].rename(columns={"type": "group_type"}),
                     features], axis=1)
    path = processed_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    import json
    (ctx.runs_dir / "encoders.json").write_text(json.dumps(encoders, indent=1, default=str), encoding="utf-8")

    off = [g for g, on in encoders["groups"].items() if not on]
    payload = {
        "builder": "generic (fraud.generic_features)", "features": model_features, "n_features": len(model_features),
        "groups_switched_off": off, "groups_on": [g for g, on in encoders["groups"].items() if on],
        "encoders_fitted_on": spec.get("encode_fit_period", "train"),
        "types": encoders.get("types"), "categorical_columns": {c: len(m) for c, m in encoders["categorical"].items()},
        "prefix_rebuild": {"prefix_rows": n, "model_features_using_later_rows": leaky,
                           "features_checked": len(prefix_rows)},
        "batch_vs_online": None,
        "single_feature_scan": {"period": spec.get("encode_fit_period", "train"),
                                "alert_above": float(leak["single_feature_alert"]), "features": scan},
        "feature_table": table_rows, "table": display_path(path),
    }
    ctx.record("features", payload)
    save_feature_list(config, {"features": model_features, "builder": "generic", "groups": groups})
    write_report(ctx, payload)
    return {"features": len(model_features), "switched_off": off}


def run(ctx):
    return run_paysim(ctx) if ctx.config["features"]["builder"] == "paysim" else run_generic(ctx)


def write_report(ctx, payload):
    p = payload["prefix_rebuild"]
    scan = payload["single_feature_scan"]
    flagged = [r["feature"] for r in scan["features"] if r["flagged"]]
    rows = [[r["feature"], r["group"], r["meaning"], fmt(r["missing_share"], "pct"), r["train_pr_auc_alone"], r["flagged"]]
            for r in payload["feature_table"]]
    body = [f"Builder: {payload['builder']}. **{len(payload['features'])} model inputs.**"]
    if payload.get("groups_switched_off") is not None:
        body.append("Feature groups on: " + (", ".join(payload["groups_on"]) or "none")
                    + ". Switched off (the data lacks the columns they need): "
                    + (", ".join(payload["groups_switched_off"]) or "none") + ".")
    body += ["## Inputs", table(["feature", "group", "meaning", "missing", f"PR-AUC alone ({scan['period']})", "flagged"], rows)]
    body += ["## Leakage checks",
             f"1. **Prefix rebuild** on the first {p['prefix_rows']:,} rows: model inputs that changed: "
             + (", ".join(p["model_features_using_later_rows"]) or "**none**") + "."]
    if "features" in p:
        later = [r for r in p["features"] if r["uses_later_rows"] and not r["in_model"]]
        if later:
            body.append("   Columns that are not model inputs but do use later rows (the check catches them): "
                        + ", ".join(f"{r['feature']} ({r['rows_changed']:,} rows changed)" for r in later) + ".")
    o = payload["batch_vs_online"]
    body.append("2. **Batch vs online**: " + (f"{o['rows_checked']:,} sampled rows rebuilt through the serving path; largest "
                                             f"difference {o['largest_difference']:.3g}." if o else
                                             "no online scoring path for this dataset yet (not checked)."))
    body.append(f"3. **Single-input scan** (PR-AUC above {scan['alert_above']}): " + (", ".join(flagged) if flagged else "none flagged") + ".")
    if payload.get("cache_verification"):
        v = payload["cache_verification"]
        body.append(f"\nThe full rebuild from the raw CSV matches the cached table models v1-v3 trained on: **{fmt(v['all_match'])}** "
                    f"({len(v['columns'])} columns, {v['n_rows']:,} rows).")
    ctx.write_report(TITLE, "\n\n".join(body))


__all__ = ["run", "load_frame"]
