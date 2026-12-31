"""Thresholds with a review-capacity cap and a wrongful-block cost that grows with the amount.

IEEE-CIS model v2's costs (configs/ieee_cis.yaml, ``model_v2.costs``):

* a missed fraud (ALLOW) costs its amount;
* a wrongful block (a legitimate transaction in BLOCK) costs
  max(at_least, share_of_amount x amount);
* every transaction sent to REVIEW costs ``review``.

The review rate (the share of all transactions sent to review) must stay at
or below the cap. Among the pairs that respect it, the choice is the one with
the lowest worst-case cost when each threshold's odds are scaled anywhere
within the margin (the PaySim safety rule; margin 1 is the plain minimum).
"""

from __future__ import annotations

import numpy as np

from fraud.evaluation import shift_odds

NEVER = 2.0  # a threshold above every probability


def block_costs(amounts, at_least: float, share_of_amount: float) -> np.ndarray:
    amounts = np.asarray(amounts, dtype=np.float64)
    return np.maximum(at_least, share_of_amount * amounts)


def tiers(probs, t_review, t_block) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = np.asarray(probs)
    block = probs >= t_block
    review = (probs >= t_review) & ~block
    allow = ~block & ~review
    return allow, review, block


def row_costs(y, probs, amounts, t_review, t_block, costs: dict) -> np.ndarray:
    """Each transaction's cost; they add up to ``cost_report``'s total."""
    y = np.asarray(y).astype(bool)
    amounts = np.asarray(amounts, dtype=np.float64)
    allow, review, block = tiers(probs, t_review, t_block)
    wrongful_block = block_costs(amounts, **costs["false_block"])
    out = np.zeros(len(y))
    out[allow & y] = amounts[allow & y]
    out[block & ~y] = wrongful_block[block & ~y]
    out[review] = costs["review"]
    return out


def cost_report(y, probs, amounts, t_review, t_block, costs: dict) -> dict:
    y = np.asarray(y).astype(bool)
    amounts = np.asarray(amounts, dtype=np.float64)
    allow, review, block = tiers(probs, t_review, t_block)
    n, n_fraud, n_legit = len(y), int(y.sum()), int((~y).sum())
    per_row = row_costs(y, probs, amounts, t_review, t_block, costs)
    return {
        "t_review": float(t_review), "t_block": float(t_block),
        "total_cost": float(per_row.sum()),
        "missed_fraud_cost": float(amounts[allow & y].sum()),
        "wrongful_block_cost": float(per_row[block & ~y].sum()),
        "review_cost": float(per_row[review].sum()),
        "fraud_caught": int((~allow & y).sum()),
        "fraud_allowed": int((allow & y).sum()),
        "fraud_reviewed": int((review & y).sum()),
        "fraud_blocked": int((block & y).sum()),
        "legit_reviewed": int((review & ~y).sum()),
        "legit_blocked": int((block & ~y).sum()),
        "review_rate": float(review.sum() / n) if n else 0.0,
        "block_rate": float(block.sum() / n) if n else 0.0,
        "legit_reviewed_pct": float((review & ~y).sum() / n_legit) if n_legit else 0.0,
        "recall": float((~allow & y).sum() / n_fraud) if n_fraud else 0.0,
        "n_rows": n, "n_fraud": n_fraud,
    }


class _SortedCosts:
    """Prefix sums over the scores in ascending order, so any threshold pair's cost is a lookup."""

    def __init__(self, y, probs, amounts, costs: dict):
        y = np.asarray(y).astype(bool)
        probs = np.asarray(probs, dtype=np.float64)
        amounts = np.asarray(amounts, dtype=np.float64)
        order = np.argsort(probs, kind="stable")
        self.sorted_probs = probs[order]
        self.n = len(probs)
        self.review_cost = float(costs["review"])
        fraud_amount = np.where(y[order], amounts[order], 0.0)
        legit_block_cost = np.where(~y[order], block_costs(amounts[order], **costs["false_block"]), 0.0)
        self.fraud_amount_below = np.r_[0.0, np.cumsum(fraud_amount)]
        self.legit_block_cost_below = np.r_[0.0, np.cumsum(legit_block_cost)]
        self.total_legit_block_cost = float(self.legit_block_cost_below[-1])

    def position(self, t):
        return np.searchsorted(self.sorted_probs, t, side="left")

    def review_part(self, t):
        """The part of the cost set by the review threshold: missed fraud below it, minus reviews it saves."""
        p = self.position(t)
        return self.fraud_amount_below[p] - self.review_cost * p

    def block_part(self, t):
        """The part set by the block threshold: wrongful blocks above it, plus reviews below it."""
        p = self.position(t)
        return self.review_cost * p + self.total_legit_block_cost - self.legit_block_cost_below[p]


def _worst_case(values_at, grid, odds_margin, margin_points):
    if odds_margin <= 1:
        return values_at(grid)
    factors = np.exp(np.linspace(-np.log(odds_margin), np.log(odds_margin), margin_points))
    return np.max([values_at(shift_odds(grid, f)) for f in factors], axis=0)


def choose(y, probs, amounts, costs: dict, review_cap: float | None, grid, odds_margin: float = 1.0,
           margin_points: int = 9) -> dict:
    """The threshold pair with the lowest worst-case cost whose review rate is at most ``review_cap``.

    ``review_cap=None`` means no cap. The cap is checked at the chosen
    thresholds themselves, on the rows given.
    """
    curve = _SortedCosts(y, probs, amounts, costs)
    grid = np.unique(np.r_[np.asarray(grid, dtype=np.float64), NEVER])
    positions = curve.position(grid)
    review_part = _worst_case(curve.review_part, grid, odds_margin, margin_points)
    block_part = _worst_case(curve.block_part, grid, odds_margin, margin_points)
    max_reviews = curve.n if review_cap is None else int(np.floor(review_cap * curve.n))

    best_total, best_pair = np.inf, None
    for b in range(len(grid)):
        # Review thresholds at or below the block threshold whose review band fits the cap.
        lowest_allowed = np.searchsorted(positions, positions[b] - max_reviews, side="left")
        candidates = review_part[lowest_allowed:b + 1]
        if len(candidates) == 0:
            continue
        r = lowest_allowed + int(np.argmin(candidates))
        total = block_part[b] + review_part[r]
        if total < best_total:
            best_total, best_pair = total, (r, b)
    r, b = best_pair
    return {"t_review": float(grid[r]), "t_block": float(grid[b]), "review_cap": review_cap,
            "odds_margin": float(odds_margin), "worst_case_cost_within_margin": float(best_total)}
