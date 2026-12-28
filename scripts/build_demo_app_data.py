"""Pick the demo payments app's preset payments from real held-out transactions.

Writes demo-app/presets.json. Every preset is a row of api/data/replay.csv
(held-out days 14-16, built by scripts/build_demo_data.py), sent exactly as it
happened. A row is used only if the serving model and the starting policy
(configs/service/decision_policy.yaml) give it the same decision in all the
states a demo service can be in:

- a fresh service (recipient history from api/data/replay_history.csv only),
- after the live feed has replayed every earlier row,
- after the same payment was already sent once, twice or three times
  (each tap in the demo app stores the payment as history).

    python scripts/build_demo_app_data.py
"""

import csv
import json
from pathlib import Path

from fraud.config import PROJECT_ROOT
from fraud.features import compute_online_features, to_model_frame
from fraud.registry import load_bundle
from fraud.service.decision_rules import decide, load_default_policy, transaction_facts
from fraud.serving import Scorer

REPLAY = PROJECT_ROOT / "api" / "data" / "replay.csv"
HISTORY = PROJECT_ROOT / "api" / "data" / "replay_history.csv"
OUT = PROJECT_ROOT / "demo-app" / "presets.json"
FLOATS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
REPEATS = 3

# What each preset is for, and what the row must be. Rows are taken in time order.
WANTED = [
    {"id": "everyday", "title": "Pay a friend", "decision": "APPROVE", "fraud": 0, "types": ("TRANSFER",), "max_amount": 50_000},
    {"id": "shop", "title": "Pay a shop", "decision": "APPROVE", "fraud": 0, "types": ("PAYMENT",), "max_amount": 5_000},
    {"id": "verify", "title": "Unusual transfer: verify it is you", "decision": "STEP_UP", "fraud": 0,
     "types": ("TRANSFER", "CASH_OUT"), "max_amount": 500_000},
    {"id": "fraud", "title": "Account takeover: the balance is emptied", "decision": "BLOCK", "fraud": 1,
     "types": ("TRANSFER",), "max_amount": 10_000_000},
    {"id": "cash_out", "title": "Cash-out after a takeover", "decision": "BLOCK", "fraud": 1, "types": ("CASH_OUT",),
     "max_amount": 10_000_000},
]


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def decision(scorer: Scorer, policy: dict, txn: dict, steps: list, amounts: list) -> tuple[str, float]:
    features = compute_online_features(
        history_steps=steps, history_amounts=amounts, step=txn["step"], type=txn["type"], amount=txn["amount"],
        old_balance_origin=txn["oldbalanceOrg"], new_balance_origin=txn["newbalanceOrig"],
        old_balance_destination=txn["oldbalanceDest"], new_balance_destination=txn["newbalanceDest"])
    scored = scorer.score_frame(to_model_frame([features], scorer.base_columns), current_day=txn["step"] // 24).iloc[0]
    result, _ = decide(policy, scored["tier"], transaction_facts(txn, features))
    return result, float(scored["fraud_probability"])


def main():
    scorer = Scorer(load_bundle("fraud_scorer"))
    policy = load_default_policy()
    seeded: dict[str, tuple[list, list]] = {}
    for h in read(HISTORY):
        steps, amounts = seeded.setdefault(h["nameDest"], ([], []))
        steps.append(int(h["step"]))
        amounts.append(float(h["amount"]))
    replayed = {k: (list(v[0]), list(v[1])) for k, v in seeded.items()}

    picked, used_accounts = {}, set()
    for number, row in enumerate(read(REPLAY), start=1):
        txn = {"step": int(row["step"]), "type": row["type"], "nameOrig": row["nameOrig"], "nameDest": row["nameDest"],
               **{k: float(row[k]) for k in FLOATS}}
        fresh_steps, fresh_amounts = seeded.get(txn["nameDest"], ([], []))
        live_steps, live_amounts = replayed.setdefault(txn["nameDest"], ([], []))
        for want in WANTED:
            if want["id"] in picked or txn["type"] not in want["types"] or txn["amount"] > want["max_amount"]:
                continue
            if int(row["actual_fraud"]) != want["fraud"] or txn["nameDest"] in used_accounts or txn["nameOrig"] in used_accounts:
                continue
            states = [(fresh_steps, fresh_amounts), (live_steps, live_amounts)]
            states += [(fresh_steps + [txn["step"]] * k, fresh_amounts + [txn["amount"]] * k) for k in range(1, REPEATS + 1)]
            results = [decision(scorer, policy, txn, s, a) for s, a in states]
            if all(r[0] == want["decision"] for r in results):
                picked[want["id"]] = {**want, "row": number, "transaction": txn, "actual_fraud": want["fraud"],
                                      "fraud_probability_fresh": results[0][1]}
                used_accounts.update({txn["nameOrig"], txn["nameDest"]})
        live_steps.append(txn["step"])
        live_amounts.append(txn["amount"])
        if len(picked) == len(WANTED):
            break

    missing = [w["id"] for w in WANTED if w["id"] not in picked]
    if missing:
        raise SystemExit(f"No stable row found for: {missing}")
    presets = []
    for want in WANTED:
        p = picked[want["id"]]
        presets.append({key: p[key] for key in ("id", "title", "decision", "row", "actual_fraud", "transaction",
                                                "fraud_probability_fresh")})
    out = {
        "_source": "scripts/build_demo_app_data.py",
        "_what": ("Real held-out transactions (days 14-16) from api/data/replay.csv, row numbers counted from 1. "
                  "Each gets the stated decision from the serving model and the starting policy on a fresh service, "
                  "after the live feed, and after being sent up to three times."),
        "model": {"name": scorer.name, "version": scorer.version},
        "presets": presets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for p in presets:
        t = p["transaction"]
        print(f"{p['id']:10s} row {p['row']:5d} {t['type']:9s} {t['amount']:>14,.2f} -> {p['decision']:7s} "
              f"(fraud={p['actual_fraud']}, probability {p['fraud_probability_fresh']:.3g})")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
