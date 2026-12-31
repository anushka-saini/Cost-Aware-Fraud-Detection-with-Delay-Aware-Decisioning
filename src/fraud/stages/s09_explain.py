"""09 Explanations: what the model relies on, and where it fails.

* **What it relies on**: SHAP values of the approved model on the
  explanation period (every fraud plus a fixed random sample of legitimate
  transactions), mean absolute contribution in log-odds, separately for fraud
  and legitimate rows. Paired inputs (hour sine/cosine, weekday sine/cosine)
  are added together.
* **Where it fails**: the test result broken down by group (transaction type)
  and by amount quartile; the frauds it scored lowest.

This only describes the existing test result; nothing is chosen. The group
totals must add up to the final test's numbers exactly, or the stage stops.

Frozen mode (PaySim): rebuilt for the registered model v3 bundle and checked
against the record's ``explainability`` and ``breakdown_by_type_and_amount``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.evaluation import cost_report
from fraud.pipeline.dataset import load_frame, xy
from fraud.pipeline.report import fmt, table
from fraud.pipeline.scoring import approved_scorer

TITLE = "Explanations"
QUESTION = "What the model relies on, where it fails"
SECTIONS = ["explain", "periods", "package"]
UPSTREAM = ["final_test", "final_test_reproduction"]
PAIRS = {"time_of_day": ("hour_sin", "hour_cos"), "day_of_week": ("weekday_sin", "weekday_cos")}
CHECK_KEYS = ("total_cost", "fraud_allowed", "fraud_reviewed", "fraud_blocked", "legit_reviewed", "legit_blocked")


def files(ctx):
    return []


def shap_by_feature(scorer, X: pd.DataFrame) -> pd.DataFrame:
    frame = scorer.model_frame(X)
    values = np.mean([np.asarray(e.shap_values(frame)) for e in scorer._tree_explainers()], axis=0)
    if values.ndim == 3:                           # one slice per class (random forest)
        values = values[..., 1]
    out = pd.DataFrame(values, columns=scorer.feature_columns, index=X.index)
    for name, (a, b) in PAIRS.items():
        if a in out and b in out:
            out[name] = out.pop(a) + out.pop(b)
    return out


def importance(ctx, scorer) -> dict:
    config = ctx.config
    spec = config["explain"]
    features = scorer.feature_columns
    frame = load_frame(config, features, [spec["period"]])
    X, y = xy(frame, config, config.days(spec["period"]), features)
    fraud = X[y == 1]
    legit = X[y == 0]
    legit = legit.sample(min(int(spec["n_legit_sample"]), len(legit)), random_state=int(spec["sample_seed"]))
    try:
        shap_fraud, shap_legit = shap_by_feature(scorer, fraud), shap_by_feature(scorer, legit)
    except Exception as error:   # not a tree model
        return {"days": config.days(spec["period"]), "skipped": f"SHAP tree explainer not available: {error}"}
    rows = [{"feature": name, "fraud_mean_abs": float(shap_fraud[name].abs().mean()),
             "fraud_mean": float(shap_fraud[name].mean()), "legit_mean_abs": float(shap_legit[name].abs().mean()),
             "legit_mean": float(shap_legit[name].mean())} for name in shap_fraud.columns]
    rows.sort(key=lambda r: r["fraud_mean_abs"], reverse=True)
    return {"model": {"name": scorer.name, "version": scorer.version}, "days": config.days(spec["period"]),
            "n_fraud": len(fraud), "n_legit_sample": len(legit), "units": "log-odds", "sample_seed": int(spec["sample_seed"]),
            "features": rows}


def group_row(name: str, part: pd.DataFrame, label: str) -> dict:
    fraud = part[label] == 1
    flagged = part["tier"] != "ALLOW"
    n_fraud = int(fraud.sum())
    return {
        "group": name, "n_rows": int(len(part)), "n_fraud": n_fraud,
        "recall": float((flagged & fraud).sum() / n_fraud) if n_fraud else None,
        "block_recall": float(((part["tier"] == "BLOCK") & fraud).sum() / n_fraud) if n_fraud else None,
        "fraud_allowed": int((~flagged & fraud).sum()),
        "review_rate": float((part["tier"] == "REVIEW").mean()),
        "block_rate": float((part["tier"] == "BLOCK").mean()),
        "legit_blocked": int(((part["tier"] == "BLOCK") & ~fraud).sum()),
    }


def card_breakdown(config, held: pd.DataFrame, card_spec: dict, label: str) -> list[dict]:
    """Test rows from cards seen before the test period against cards new in it."""
    test_start = min(config.days("test"))
    seen_before = held[card_spec["first_day_column"]] < test_start
    return [group_row("seen before the test period", held[seen_before], label),
            group_row("new in the test period", held[~seen_before], label)]


def breakdown(ctx, scorer, final_point: dict) -> dict:
    config = ctx.config
    spec = config["explain"]
    label, amount = config.label_column, config.amount_column
    group_spec = spec["groups"]["type"]
    extra = list(group_spec.get("from_one_hot", [])) or [group_spec["column"]]
    features = scorer.feature_columns
    card_spec = spec["groups"].get("card")
    if card_spec:
        extra.append(card_spec["first_day_column"])
    frame = load_frame(config, list(dict.fromkeys([*features, *extra])), ["test"])
    held = frame.copy()
    scored = scorer.score_frame(held[features])
    held["probability"] = scored["fraud_probability"].to_numpy()
    held["tier"] = scored["tier"].to_numpy()
    if group_spec.get("from_one_hot"):
        names = [c.removeprefix("type_") for c in group_spec["from_one_hot"]]
        held["group"] = [names[i] for i in np.argmax(held[group_spec["from_one_hot"]].to_numpy(), axis=1)]
    else:
        held["group"] = held[group_spec["column"]].astype("string").fillna("missing")
        names = list(held["group"].value_counts().index)

    point = cost_report(held[label], held["probability"], held[amount], scorer.t_review, scorer.t_block)
    for key in CHECK_KEYS:
        if point[key] != final_point[key]:
            raise SystemExit(f"{key} is {point[key]}, but the final test recorded {final_point[key]}: stopping")

    by_type = [group_row(t, held[held["group"] == t], label) for t in names]
    edges = held[amount].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy()
    held["quartile"] = pd.cut(held[amount], bins=edges, labels=["Q1", "Q2", "Q3", "Q4"], include_lowest=True)
    by_amount = []
    for i, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        row = group_row(q, held[held["quartile"] == q], label)
        by_amount.append({**row, "amount_from": float(edges[i]), "amount_to": float(edges[i + 1])})
    lowest = held[held[label] == 1].sort_values("probability", kind="stable").head(10)
    card_spec = spec["groups"].get("card")
    by_card = card_breakdown(config, held, card_spec, label) if card_spec else None
    return {
        "model": {"name": scorer.name, "version": scorer.version, "t_review": scorer.t_review, "t_block": scorer.t_block},
        "days": config.days("test"), "n_rows": int(len(held)), "n_fraud": int(held[label].sum()),
        "check": "totals match the final test exactly",
        "by_type": by_type, "by_amount_quartile": by_amount,
        **({"by_card": by_card} if by_card else {}),
        "lowest_scored_frauds": [{"group": r["group"], "amount": float(r[amount]), "probability": float(r["probability"]),
                                  "tier": r["tier"]} for _, r in lowest.iterrows()],
    }


def run(ctx):
    config = ctx.config
    scorer = approved_scorer(ctx)
    final = ctx.section("final_test_reproduction" if config.frozen else "final_test")
    payload = {"importance": importance(ctx, scorer), "breakdown": breakdown(ctx, scorer, final["challenger"]["operating_point"])}
    ctx.record("explanations", payload)
    out = {}
    if config.frozen:
        from fraud.pipeline.reproduce import compare
        record = ctx.legacy_record()
        reproduction = {"explainability": compare(record["explainability"], payload["importance"]),
                        "breakdown_by_type_and_amount": compare(record["breakdown_by_type_and_amount"], payload["breakdown"])}
        ctx.record("reproduction_09", reproduction)
        out["reproduction"] = {k: v["passed"] for k, v in reproduction.items()}
    write_report(ctx, payload)
    return out


def write_report(ctx, payload):
    imp, br = payload["importance"], payload["breakdown"]
    body = []
    if "features" in imp:
        rows = [[r["feature"], r["fraud_mean_abs"], r["legit_mean_abs"]] for r in imp["features"][:15]]
        body += [f"## What the model relies on (days {', '.join(map(str, imp['days']))})",
                 f"Mean |SHAP| in log-odds over {imp['n_fraud']:,} frauds and a sample of {imp['n_legit_sample']:,} "
                 "legitimate transactions.", table(["input", "fraud rows", "legitimate rows"], rows)]
    else:
        body += ["## What the model relies on", imp["skipped"]]

    def rows_for(groups):
        return [[g["group"], g["n_rows"], g["n_fraud"], fmt(g["recall"], "pct"), g["fraud_allowed"], fmt(g["review_rate"], "pct"),
                 fmt(g["block_rate"], "pct"), g["legit_blocked"]] for g in groups]
    headers = ["group", "rows", "fraud", "caught", "fraud let through", "review rate", "block rate", "wrongful blocks"]
    body += ["## Where it catches fraud, and where it fails (test period)", "By type:", table(headers, rows_for(br["by_type"])),
             "By amount quartile (quartiles of all test amounts):", table(headers, rows_for(br["by_amount_quartile"])),
             *(["By card:", table(headers, rows_for(br["by_card"]))] if br.get("by_card") else []),
             "The frauds it scored lowest:",
             table(["group", "amount", "probability", "tier"],
                   [[r["group"], r["amount"], r["probability"], r["tier"]] for r in br["lowest_scored_frauds"]],
                   ["auto", "money", "threshold", "auto"])]
    ctx.write_report(TITLE, "\n\n".join(body))
