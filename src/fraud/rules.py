"""Hand-written rules, defined in the dataset config and scored like a model.

A rule is a pandas expression over the feature table (``when``). Its tier is
chosen on the design days: BLOCK when blocking its hits is cheaper than
reviewing them, i.e. when more than ``1 - review / false_block`` of its hits
are fraud (80% with costs 1 and 5); otherwise REVIEW. A rule with a
``{cut_off}`` placeholder gets its cut-off from a search on the design days.
The engine combines rules: each transaction gets the highest tier any rule gives.

This is the method of ``scripts/rule_baselines.py`` (model v3's rule baselines),
with the rules moved into ``configs/<dataset>.yaml``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.evaluation import cost_report

TIERS = {"ALLOW": 0, "REVIEW": 1, "BLOCK": 2}
# cost_report works on probabilities and two thresholds; a tier becomes a
# stand-in probability that lands in the right band.
STAND_IN_PROBABILITY = np.array([0.0, 0.5, 1.0])
STAND_IN_THRESHOLDS = {"t_review": 0.25, "t_block": 0.75}


class RuleSet:
    def __init__(self, spec: dict, cost_false_block: float, cost_review: float, label_column: str, amount_column: str):
        self.definitions = {d["key"]: d for d in spec["definitions"]}
        self.engine = spec.get("engine")
        self.block_precision = 1 - cost_review / cost_false_block
        self.label, self.amount = label_column, amount_column

    # --- one rule ----------------------------------------------------------

    def hits(self, d: pd.DataFrame, key: str, cut_off: float | None = None) -> np.ndarray:
        expression = self.definitions[key]["when"]
        if "{cut_off}" in expression:
            if cut_off is None:
                raise ValueError(f"rule {key} needs a cut-off")
            expression = expression.replace("{cut_off}", repr(float(cut_off)))
        return np.asarray(d.eval(expression, engine="python"), dtype=bool)

    def tier_for(self, d: pd.DataFrame, hit: np.ndarray) -> str:
        if int(hit.sum()) == 0:
            return "REVIEW"
        precision = d[self.label].to_numpy()[hit].mean()
        return "BLOCK" if precision > self.block_precision else "REVIEW"

    def apply(self, d: pd.DataFrame, plan: dict, key: str) -> np.ndarray:
        """Tier (0 allow, 1 review, 2 block) of each row under one rule or the engine."""
        tiers = np.zeros(len(d), dtype=int)
        parts = self.engine["combine"] if self.engine and key == self.engine["key"] else [key]
        for part in parts:
            hit = self.hits(d, part, plan["cut_offs"].get(part))
            tiers = np.where(hit, np.maximum(tiers, TIERS[plan["tiers"][part]]), tiers)
        return tiers

    @property
    def keys(self) -> list[str]:
        return list(self.definitions) + ([self.engine["key"]] if self.engine else [])

    def text(self, key: str) -> dict:
        source = self.definitions.get(key) or self.engine
        return {"label": source["label"], "description": source["description"]}

    # --- measuring ---------------------------------------------------------

    def report(self, d: pd.DataFrame, tiers: np.ndarray) -> dict:
        y = d[self.label].to_numpy()
        point = cost_report(y, STAND_IN_PROBABILITY[tiers], d[self.amount].to_numpy(), **STAND_IN_THRESHOLDS)
        return describe(point, n_rows=len(d), n_fraud=int(y.sum()))

    # --- design ------------------------------------------------------------

    def design(self, design: pd.DataFrame) -> dict:
        """Tiers and cut-offs, chosen on the design days only."""
        plan = {"tiers": {}, "cut_offs": {}, "searches": {}}
        searched = [k for k, d in self.definitions.items() if "cut_off_search" in d]
        for key in self.definitions:
            if key not in searched:
                plan["tiers"][key] = self.tier_for(design, self.hits(design, key))
        for key in searched:
            plan["searches"][key] = self._search(design, key, plan)
            plan["cut_offs"][key] = plan["searches"][key]["cut_off"]
            plan["tiers"][key] = self.tier_for(design, self.hits(design, key, plan["cut_offs"][key]))
        return plan

    def _search(self, design: pd.DataFrame, key: str, plan: dict) -> dict:
        spec = self.definitions[key]["cut_off_search"]
        among = np.asarray(design.eval(spec["among"], engine="python"), dtype=bool)
        values = design.loc[among, spec["column"]]
        low, high = spec["percentiles"]
        candidates = np.unique(np.round(np.percentile(values, np.arange(low, high)), int(spec["decimals"])))
        costs = []
        for cut in candidates:
            trial = {"tiers": {**plan["tiers"], key: spec["tier"]}, "cut_offs": {**plan["cut_offs"], key: float(cut)}}
            target = self.engine["key"] if spec["objective"] == "rule_engine" else key
            costs.append(self.report(design, self.apply(design, trial, target))["total_cost"])
        best = int(np.argmin(costs))
        return {"cut_off": float(candidates[best]), "engine_cost_on_design_days": float(costs[best]),
                "candidates_tried": len(candidates),
                "candidate_rule": f"every percentile {low}-{high - 1} of {spec['column']} where {spec['among']}, "
                                  "on the design days"}


def describe(point: dict, n_rows: int, n_fraud: int) -> dict:
    """The measures shown for every rule (and for a model, for comparison)."""
    fraud_flagged = point["fraud_reviewed"] + point["fraud_blocked"]
    flagged = fraud_flagged + point["legit_reviewed"] + point["legit_blocked"]
    return {
        "n_rows": n_rows, "n_fraud": n_fraud,
        "recall": fraud_flagged / n_fraud if n_fraud else None,
        "precision": fraud_flagged / flagged if flagged else None,
        "total_cost": point["total_cost"],
        "fraud_allowed": point["fraud_allowed"], "fraud_allowed_amount": point["fraud_allowed_amount"],
        "review_rate": (point["fraud_reviewed"] + point["legit_reviewed"]) / n_rows,
        "block_rate": (point["fraud_blocked"] + point["legit_blocked"]) / n_rows,
        "legit_blocked": point["legit_blocked"], "legit_reviewed_pct": point["legit_reviewed_pct"],
    }
