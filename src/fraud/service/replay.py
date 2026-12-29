"""Held-out transactions for replays: api/data/replay.csv, built by
scripts/build_demo_data.py.

The dashboard's demo replay, the policy preview, the streaming traffic
generator and the API benchmark all read it.
"""

import csv
from pathlib import Path

from fraud.service.settings import get_service_settings

MONEY_FIELDS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def load_replay(path=None) -> list[dict]:
    """The replay rows in time order, as raw transactions with ``actual_fraud``."""
    path = Path(path or get_service_settings().replay_path)
    if not path.is_file():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            row = {"step": int(record["step"]), "type": record["type"],
                   "nameOrig": record["nameOrig"], "nameDest": record["nameDest"]}
            row.update({field: float(record[field]) for field in MONEY_FIELDS})
            row["actual_fraud"] = int(record["actual_fraud"])
            rows.append(row)
    return rows
