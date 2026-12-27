"""04 Baselines: what do rules and trivial policies achieve?

A model has to beat what a fraud team would do without one. Two kinds of baseline:

* **Trivial policies**: allow everything, review everything, block everything.
* **Hand-written rules** from the config (``rules``), designed on the design
  periods only (train + tune): their tiers, and any cut-off, are chosen there.
  The "best rule" is the cheapest one on the design periods.

Scored here on the design and calibration periods. The test period is
scored once, in stage 07, next to the model.
"""

from __future__ import annotations

import numpy as np

from fraud.evaluation import cost_report
from fraud.pipeline.dataset import load_frame
from fraud.pipeline.report import days_text, fmt, table
from fraud.rules import RuleSet, describe

TITLE = "Baselines"
QUESTION = "What do rules and trivial policies achieve?"
SECTIONS = ["rules", "costs", "periods"]
UPSTREAM = ["splits"]
TRIVIAL = {"allow_everything": (2.0, 2.0), "review_everything": (0.0, 2.0), "block_everything": (0.0, 0.0)}


def files(ctx):
    return []


def rule_set(config) -> RuleSet:
    return RuleSet(config["rules"], config.cost_false_block, config.cost_review, config.label_column, config.amount_column)


def rule_frame(config, periods):
    columns = list(dict.fromkeys([config.amount_column, *config["rules"].get("extra_columns", [])]))
    return load_frame(config, columns, periods)


def trivial(frame, config) -> dict:
    y, amounts = frame[config.label_column].to_numpy(), frame[config.amount_column].to_numpy()
    out = {}
    for name, (t_review, t_block) in TRIVIAL.items():
        point = cost_report(y, np.full(len(y), 0.5), amounts, t_review, t_block)
        out[name] = describe(point, len(y), int(y.sum()))
    return out


def run(ctx):
    config = ctx.config
    design_periods = config["rules"]["design_periods"]
    rules = rule_set(config)
    frame = rule_frame(config, [*design_periods, "calibrate"])
    design = frame[frame[config.day_column].isin(config.days_of(design_periods))]
    calibrate = frame[frame[config.day_column].isin(config.days("calibrate"))]
    ctx.log(f"design rows {len(design):,}; calibration rows {len(calibrate):,}")

    plan = rules.design(design)
    rows = []
    for key in rules.keys:
        row = {"key": key, **rules.text(key), "tier": plan["tiers"].get(key, (rules.engine or {}).get("tier_text", "highest of the rules combined")),
               "design_days": rules.report(design, rules.apply(design, plan, key)),
               "calibrate": rules.report(calibrate, rules.apply(calibrate, plan, key))}
        rows.append(row)
    best = min(rows, key=lambda r: r["design_days"]["total_cost"])
    search = next(iter(plan["searches"].values()), None)
    payload = {
        "design_periods": design_periods, "design_days": config.days_of(design_periods),
        "tier_rule": f"BLOCK when more than {rules.block_precision:.0%} of a rule's hits on the design days are fraud, "
                     "otherwise REVIEW",
        "block_precision_needed": rules.block_precision,
        "plan": {"tiers": plan["tiers"], "cut_offs": plan["cut_offs"]},
        "cut_off_search": search, "cut_off_searches": plan["searches"],
        "costs": {"fraud_allowed": "its amount", "wrongful_block": config.cost_false_block, "review": config.cost_review},
        "rules": rows, "best_rule": best["key"], "best_rule_chosen_by": "lowest total cost on the design days",
        "trivial": {"design_days": trivial(design, config), "calibrate": trivial(calibrate, config)},
    }
    ctx.record("baselines", payload)

    table_rows = []
    for r in rows:
        for period in ("design_days", "calibrate"):
            m = r[period]
            table_rows.append([r["key"], r["tier"], "design" if period == "design_days" else "calibrate", m["total_cost"],
                               m["fraud_allowed"], fmt(m["recall"], "pct"), fmt(m["review_rate"], "pct"),
                               fmt(m["block_rate"], "pct")])
    triv = [[name, "calibrate", m["total_cost"], m["fraud_allowed"], fmt(m["review_rate"], "pct"), fmt(m["block_rate"], "pct")]
            for name, m in payload["trivial"]["calibrate"].items()]
    body = [
        f"Rules are designed on {days_text(payload['design_days'])} only. {payload['tier_rule']}.",
        "## Rules", "\n".join(f"- **{r['key']}** ({r['tier']}): {r['description']}" for r in rows),
        (f"Cut-off found on the design days: **{fmt(search['cut_off'], 'money')}** ({search['candidates_tried']} candidates)."
         if search else ""),
        table(["rule", "tier", "period", "cost", "fraud let through", "recall", "review rate", "block rate"], table_rows,
              ["auto", "auto", "auto", "money", "int", "auto", "auto", "auto"]),
        f"Best rule on the design days: **{best['key']}**. It is scored on the test period in stage 07.",
        "## Trivial policies (calibration period)",
        table(["policy", "period", "cost", "fraud let through", "review rate", "block rate"], triv,
              ["auto", "auto", "money", "int", "auto", "auto"]),
    ]
    ctx.write_report(TITLE, "\n\n".join(b for b in body if b))
    return {"best_rule": best["key"], "best_rule_design_cost": best["design_days"]["total_cost"]}
