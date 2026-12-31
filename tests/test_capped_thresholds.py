"""Thresholds with a review cap and an amount-based wrongful-block cost (IEEE-CIS model v2)."""

import numpy as np

from fraud import capped_thresholds as ct

COSTS = {"false_block": {"at_least": 25.0, "share_of_amount": 0.10}, "review": 3.0}


def sample(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.08
    probs = np.clip(np.where(y, rng.beta(4, 2, n), rng.beta(1, 6, n)), 0, 1)
    amounts = rng.gamma(1.5, 120.0, n)
    return y, probs, amounts


def test_block_cost_is_the_larger_of_the_floor_and_the_share():
    assert ct.block_costs([10.0, 250.0, 1000.0], 25.0, 0.10).tolist() == [25.0, 25.0, 100.0]


def test_cost_report_adds_up():
    y, probs, amounts = sample()
    report = ct.cost_report(y, probs, amounts, 0.3, 0.7, COSTS)
    parts = report["missed_fraud_cost"] + report["wrongful_block_cost"] + report["review_cost"]
    assert np.isclose(report["total_cost"], parts)
    assert np.isclose(report["total_cost"], ct.row_costs(y, probs, amounts, 0.3, 0.7, COSTS).sum())
    assert report["fraud_caught"] + report["fraud_allowed"] == report["n_fraud"]


def test_choice_matches_a_search_of_every_pair():
    y, probs, amounts = sample()
    grid = np.unique(np.round(np.linspace(0, 1, 41), 3))
    for cap in (None, 0.05, 0.2):
        chosen = ct.choose(y, probs, amounts, COSTS, cap, grid)
        best = np.inf
        for i, t_review in enumerate(np.r_[grid, ct.NEVER]):
            for t_block in np.r_[grid, ct.NEVER][i:]:
                report = ct.cost_report(y, probs, amounts, t_review, t_block, COSTS)
                if cap is None or report["review_rate"] <= cap:
                    best = min(best, report["total_cost"])
        chosen_cost = ct.cost_report(y, probs, amounts, chosen["t_review"], chosen["t_block"], COSTS)["total_cost"]
        assert np.isclose(chosen_cost, best)


def test_the_cap_holds_at_the_chosen_thresholds():
    y, probs, amounts = sample(seed=4)
    grid = np.unique(np.quantile(probs, np.linspace(0, 1, 300)))
    for cap in (0.01, 0.05, 0.10):
        chosen = ct.choose(y, probs, amounts, COSTS, cap, grid, odds_margin=2.0)
        report = ct.cost_report(y, probs, amounts, chosen["t_review"], chosen["t_block"], COSTS)
        assert report["review_rate"] <= cap
        assert chosen["t_review"] <= chosen["t_block"]
