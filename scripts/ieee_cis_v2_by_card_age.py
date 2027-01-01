"""IEEE-CIS model v2 and v1 on days 152-182, split into cards seen before day 152 and new cards.

A report-only check: it reads the scores saved when the test days were scored
(models/runs/ieee_cis/v2/test_days.npz) and the recorded thresholds, and
changes neither the registered model nor its verdict. For each group: PR-AUC
with its interval, and at the main review cap the fraud caught, the review
rate and the wrongful blocks. The counts must match the breakdown recorded
with the test days, and the script stops if they do not.

    python scripts/ieee_cis_v2_by_card_age.py
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from fraud import capped_thresholds as ct
from fraud.card_model_data import period_mask, runs_dir
from fraud.evaluation import pr_auc_with_ci
from fraud.pipeline.config import load_config
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.results import record

SOURCE = "scripts/ieee_cis_v2_by_card_age.py"
SEEN = "seen before the test period"
NEW = "new in the test period"
COUNT_KEYS = ("n_rows", "n_fraud", "fraud_caught", "recall", "review_rate", "legit_blocked", "total_cost")


def card_age(config, period: dict) -> np.ndarray:
    """Each test row's card: seen before the first test day, or new. The same split as the recorded breakdown."""
    frame = pd.read_parquet(config.resolve(config["data"]["features"]), columns=[config.day_column, "sender_first_day"])
    rows = frame.loc[period_mask(frame[config.day_column], period)].reset_index(drop=True)
    seen = rows["sender_first_day"].to_numpy() < period["range"][0]
    return np.where(seen, SEEN, NEW)


def by_card_age(y, raw, probs, amounts, thresholds, costs, groups) -> dict:
    """PR-AUC with its interval, and the costs at the given thresholds, for each card group."""
    out = {}
    for group in (SEEN, NEW):
        mask = groups == group
        report = ct.cost_report(y[mask], probs[mask], amounts[mask], thresholds["t_review"], thresholds["t_block"],
                                costs)
        out[group] = {"pr_auc": pr_auc_with_ci(y[mask], raw[mask]), **{k: report[k] for k in COUNT_KEYS}}
    return out


def main():
    config = load_config("ieee_cis")
    with dataset_settings(config):
        run(config)


def run(config):
    v2 = config["model_v2"]
    runs = runs_dir(config)
    saved = np.load(runs / "test_days.npz")
    decision = joblib.load(runs / "decision.joblib")
    period = v2["protocol"]["test"]
    groups = card_age(config, period)
    if len(groups) != len(saved["y"]):
        raise SystemExit("the saved test-day scores do not line up with the feature file")

    main_cap = decision["main"]
    costs = v2["costs"]
    y, amounts = saved["y"], saved["amount"]
    result = {
        "v2": by_card_age(y, saved["v2_raw"], saved["v2_probs"], amounts, decision["thresholds_by_cap"][main_cap],
                          costs, groups),
        "v1": by_card_age(y, saved["v1_raw"], saved["v1_probs"], amounts, decision["v1_thresholds_by_cap"][main_cap],
                          costs, groups),
    }

    recorded = StageContext(config, "v2", "by card age", log=print).section("model_v2_test_days")
    for who in ("v2", "v1"):
        for entry in recorded["breakdown_at_main_cap"]["by_card"][who]:
            mine = result[who][entry["group"]]
            if any(mine[k] != entry[k] for k in COUNT_KEYS):
                raise SystemExit(f"{who}, {entry['group']}: the counts differ from the recorded breakdown")
    for who, groups_result in result.items():
        for group, r in groups_result.items():
            print(f"{who}, {group}: PR-AUC {r['pr_auc']['pr_auc']:.4f}, caught {r['fraud_caught']} of {r['n_fraud']}, "
                  f"review {r['review_rate']:.2%}, wrongful blocks {r['legit_blocked']}", flush=True)

    record("model_v2_by_card_age", {
        "model": v2["registry_version"],
        "days": period["range"],
        "note": "report only: the registered model, its thresholds and its verdict are unchanged",
        "card_rule": "a card is seen before if its first row (card1 + addr1 + day - D1) is before day "
                     f"{period['range'][0]}",
        "review_cap": float(main_cap.removeprefix("cap_")),
        "review_rate_counts": "every transaction in the group",
        **result,
    }, SOURCE, dataset="ieee_cis")


if __name__ == "__main__":
    main()
