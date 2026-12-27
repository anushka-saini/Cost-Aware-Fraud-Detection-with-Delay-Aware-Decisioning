"""01 Data audit: what is in the data, what is broken, which period is usable?

Reads the raw data through the dataset's adapter (so it sees exactly the
standard columns the rest of the pipeline gets) and reports:

* size, label rate, missing values and duplicate rows;
* amounts: range, zeros, negatives;
* volume and fraud by day, and which days are dense enough to use: a day is
  dense when its volume is at least ``audit.dense_share_of_median`` of the
  median day; the usable window is the longest run of dense days;
* whether the config's periods sit inside that window;
* which standard columns the adapter could fill, so which feature groups are
  on and which are switched off;
* for repeated ids (cards, accounts, merchants): how often they repeat.

Nothing here looks at model results, so it is safe to run before the split
is fixed.
"""

from __future__ import annotations

import pandas as pd

from fraud.adapters import adapter_for
from fraud.pipeline.report import days_text, figure, fmt, table

TITLE = "Data audit"
QUESTION = "What is in the data, what is broken, which period is usable?"
SECTIONS = ["data", "audit", "periods", "adapter", "columns"]
UPSTREAM: list[str] = []


def files(ctx):
    return adapter_for(ctx.config).raw_files()


def longest_run(days: list[int]) -> tuple[int, int] | None:
    if not days:
        return None
    best, start = (days[0], days[0]), days[0]
    for prev, cur in zip(days, days[1:], strict=False):
        if cur != prev + 1:
            start = cur
        if cur - start > best[1] - best[0]:
            best = (start, cur)
    return best


def audit(frame: pd.DataFrame, config) -> dict:
    adapter = adapter_for(config)
    n = len(frame)
    y = frame["label"].to_numpy()
    standard = [c for c in frame.columns if c in ("timestamp", "day", "type", "amount", "sender_id", "recipient_id",
                                                  "sender_balance_before", "sender_balance_after",
                                                  "recipient_balance_before", "recipient_balance_after", "label")]
    missing = frame.isna().mean()
    missing_rows = [{"column": c, "missing_share": float(missing[c])} for c in missing.index if missing[c] > 0]
    missing_rows.sort(key=lambda r: r["missing_share"], reverse=True)

    daily = frame.groupby("day").agg(n=("label", "size"), n_fraud=("label", "sum"), amount=("amount", "sum"))
    daily["fraud_rate"] = daily["n_fraud"] / daily["n"]
    median = float(daily["n"].median())
    share = float(config["audit"]["dense_share_of_median"])
    dense = [int(d) for d in daily.index[daily["n"] >= share * median]]
    window = longest_run(dense)
    configured = config["audit"].get("dense_days")
    period_days = config.all_days
    inside = window is not None and all(window[0] <= d <= window[1] for d in period_days)

    amount = frame["amount"]
    out = {
        "adapter": adapter.name, "licence": adapter.licence,
        "n_rows": n, "n_columns": int(frame.shape[1]), "n_fraud": int(y.sum()), "fraud_rate": float(y.mean()),
        "duplicate_rows_standard_columns": int(frame.duplicated(subset=standard).sum()),
        "amount": {"min": float(amount.min()), "median": float(amount.median()), "max": float(amount.max()),
                   "n_zero": int((amount == 0).sum()), "n_negative": int((amount < 0).sum()),
                   "fraud_median": float(amount[y == 1].median()) if y.sum() else None},
        "missing": missing_rows,
        "days": {"first": int(daily.index.min()), "last": int(daily.index.max()), "n_days": int(len(daily)),
                 "median_daily_rows": median, "dense_rule": f"at least {share:g} x the median day's rows",
                 "dense_days": dense, "usable_window": list(window) if window else None,
                 "configured_window": configured, "periods_inside_usable_window": bool(inside)},
        "daily": [{"day": int(d), "n": int(r["n"]), "n_fraud": int(r["n_fraud"]), "fraud_rate": float(r["fraud_rate"]),
                   "amount": float(r["amount"])} for d, r in daily.iterrows()],
        "capabilities": adapter.capabilities(frame),
    }
    if "type" in frame:
        by_type = frame.groupby("type", observed=True)["label"].agg(["size", "sum"])
        out["by_type"] = [{"type": str(t), "n": int(r["size"]), "n_fraud": int(r["sum"])} for t, r in by_type.iterrows()]
    repeats = {}
    for column in ("sender_id", "recipient_id"):
        if column in frame and frame[column].notna().any():
            counts = frame[column].value_counts(dropna=True)
            repeats[column] = {"distinct": int(len(counts)),
                               "share_of_rows_whose_id_repeats": float(counts[counts > 1].sum() / n),
                               "max_rows_per_id": int(counts.max())}
    out["id_repeats"] = repeats
    return out


def run(ctx):
    config = ctx.config
    frame = adapter_for(config).load_standard()
    ctx.log(f"{len(frame):,} rows loaded through the {config['data']['adapter']} adapter")
    result = audit(frame, config)
    ctx.record("audit", result)

    d = result["days"]
    daily = pd.DataFrame(result["daily"])
    chart = figure(ctx.figure_path("daily_volume"), lambda ax: (
        ax.bar(daily["day"], daily["n"], color=["#4c72b0" if x in d["dense_days"] else "#c8c8c8" for x in daily["day"]]),
        ax.set_xlabel("day"), ax.set_ylabel("transactions"),
        ax.set_title("Transactions per day (grey: below the dense-day rule)")))
    caps = result["capabilities"]
    body = [
        "## Size",
        table(["", "value"], [["rows", result["n_rows"]], ["fraud", result["n_fraud"]],
                              ["fraud rate", fmt(result["fraud_rate"], "pct")],
                              ["duplicate rows (standard columns)", result["duplicate_rows_standard_columns"]],
                              ["zero amounts", result["amount"]["n_zero"]], ["negative amounts", result["amount"]["n_negative"]],
                              ["median amount", fmt(result["amount"]["median"], "money")],
                              ["median fraud amount", fmt(result["amount"]["fraud_median"], "money")]]),
        "## Which days are usable",
        f"Rule: a day is dense when it has {d['dense_rule']} ({fmt(d['median_daily_rows'])} rows). "
        f"Longest run of dense days: **{days_text(range(d['usable_window'][0], d['usable_window'][1] + 1)) if d['usable_window'] else 'none'}**. "
        f"The config's periods cover {days_text(config.all_days)}"
        + (f" (configured window: days {d['configured_window'][0]}–{d['configured_window'][1]})" if d["configured_window"] else "")
        + (". They sit inside the usable window." if d["periods_inside_usable_window"]
           else ". **They are not all inside the usable window: check the split before modelling.**"),
        chart or "",
        "## Columns the adapter could fill",
        table(["standard column", "present"], [[c, c in caps["present"]] for c in caps["present"] + caps["absent"]]),
        "Feature groups: " + ", ".join(f"{g} **{'on' if on else 'off'}**" for g, on in caps["feature_groups"].items()) + ".",
    ]
    if result["missing"]:
        body += ["## Missing values (top 15 columns)",
                 table(["column", "missing"], [[r["column"], fmt(r["missing_share"], "pct")] for r in result["missing"][:15]])]
    if result.get("by_type"):
        body += ["## Fraud by type", table(["type", "rows", "fraud"], [[r["type"], r["n"], r["n_fraud"]] for r in result["by_type"]])]
    if result["id_repeats"]:
        body += ["## Repeated ids", table(["id", "distinct", "rows whose id repeats", "most rows for one id"],
                                          [[k, v["distinct"], fmt(v["share_of_rows_whose_id_repeats"], "pct"), v["max_rows_per_id"]]
                                           for k, v in result["id_repeats"].items()])]
    ctx.write_report(TITLE, "\n\n".join(body))

    checks = {}
    if config.frozen:
        recorded = ctx.legacy_record()["feature_verification"]
        checks["n_rows_matches_feature_verification"] = result["n_rows"] == recorded["n_rows"]
        checks["configured_window_is_usable_window"] = d["usable_window"] == d["configured_window"]
        ctx.record("reproduction_01", {"audit_checks": {**checks, "passed": all(checks.values())}})
    return {"rows": result["n_rows"], "fraud": result["n_fraud"], "usable_window": d["usable_window"], "checks": checks}
