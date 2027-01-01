"""Record the Kaggle scores of IEEE-CIS model v2's submission, as Kaggle reported them.

Kaggle scores the submission (.notes/ieee_submission.csv) by ROC-AUC on its
public and private test splits. The scores are typed in from Kaggle's page,
so this script writes exactly what it is given, with the date.

    python scripts/record_ieee_cis_kaggle_score.py --public 0.91 --private 0.89 --date 2027-01-02
"""

from __future__ import annotations

import argparse

from fraud.pipeline.config import load_config
from fraud.results import record

SOURCE = "scripts/record_ieee_cis_kaggle_score.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=float, required=True, help="Kaggle's public score (ROC-AUC)")
    parser.add_argument("--private", type=float, required=True, help="Kaggle's private score (ROC-AUC)")
    parser.add_argument("--date", required=True, help="the day Kaggle reported the scores, YYYY-MM-DD")
    args = parser.parse_args()
    config = load_config("ieee_cis")
    record("model_v2_kaggle", {
        "model": config["model_v2"]["registry_version"],
        "submission": config["model_v2"]["protocol"]["kaggle_submission"],
        "metric": "ROC-AUC, computed by Kaggle",
        "public_score": args.public,
        "private_score": args.private,
        "reported_on": args.date,
        "trained_on_days": [1, 182],
    }, SOURCE, dataset="ieee_cis")
    print(f"recorded public {args.public} and private {args.private} ({args.date})")


if __name__ == "__main__":
    main()
