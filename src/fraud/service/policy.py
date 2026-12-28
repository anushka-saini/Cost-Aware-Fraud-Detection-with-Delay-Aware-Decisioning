"""Policy versions in the database: the active policy, proposals, approval
by a second admin, rollback, and a preview of a change on replayed data."""

import copy
import csv
import threading
import time
from pathlib import Path

import numpy as np
import yaml
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.features import compute_online_features, to_model_frame
from fraud.service.core import audit, get_scorer
from fraud.service.db import PolicyVersion, User, now
from fraud.service.decision_rules import (
    DECISIONS,
    PolicyError,
    combine,
    load_default_policy,
    matching_rules,
    transaction_facts,
    validate_policy,
)
from fraud.service.settings import get_service_settings

CACHE_SECONDS = 5


# ---------------------------------------------------------------------------
# The active policy
# ---------------------------------------------------------------------------

class _ActiveCache:
    """Each worker keeps the active policy in memory and re-reads which
    version is active at most every few seconds, so an approval made on one
    worker reaches the others quickly."""

    def __init__(self):
        self.version: PolicyVersion | None = None
        self.checked_at = 0.0
        self.lock = threading.Lock()

    def clear(self):
        with self.lock:
            self.version, self.checked_at = None, 0.0


_cache = _ActiveCache()


def clear_cache():
    _cache.clear()


def ensure_default_policy(db: Session) -> bool:
    """Store configs/service/decision_policy.yaml as version 1 if no version exists yet."""
    if db.scalar(select(PolicyVersion.id).limit(1)) is not None:
        return False
    stamp = now()
    db.add(PolicyVersion(id=1, status="active", policy=load_default_policy(), summary="Starting policy from "
                         "configs/service/decision_policy.yaml", proposed_by="system", proposed_at=stamp,
                         reviewed_by="system", reviewed_at=stamp, activated_at=stamp))
    db.commit()
    clear_cache()
    return True


def active_version(db: Session) -> PolicyVersion:
    with _cache.lock:
        fresh = time.monotonic() - _cache.checked_at < CACHE_SECONDS
        if fresh and _cache.version is not None:
            return _cache.version
    version = db.scalar(select(PolicyVersion).where(PolicyVersion.status == "active"))
    if version is None:
        ensure_default_policy(db)
        version = db.scalar(select(PolicyVersion).where(PolicyVersion.status == "active"))
    db.expunge(version)          # kept between requests, so detach it from this session
    with _cache.lock:
        _cache.version, _cache.checked_at = version, time.monotonic()
    return version


def version_row(v: PolicyVersion) -> dict:
    return {
        "version": v.id, "status": v.status, "summary": v.summary, "based_on": v.based_on, "policy": v.policy,
        "preview": v.preview, "proposed_by": v.proposed_by, "proposed_at": v.proposed_at.isoformat(),
        "reviewed_by": v.reviewed_by, "reviewed_at": v.reviewed_at.isoformat() if v.reviewed_at else None,
        "review_note": v.review_note, "activated_at": v.activated_at.isoformat() if v.activated_at else None,
    }


def policy_yaml(v: PolicyVersion) -> str:
    header = (f"# Decision policy version {v.id}, exported from the service.\n"
              f"# Approved by {v.reviewed_by} on {v.reviewed_at.isoformat() if v.reviewed_at else 'n/a'}.\n")
    return header + yaml.safe_dump(v.policy, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# Proposals, approval, rollback
# ---------------------------------------------------------------------------

def _get(db: Session, version_id: int) -> PolicyVersion:
    version = db.get(PolicyVersion, version_id)
    if version is None:
        raise HTTPException(404, f"Policy version {version_id} not found")
    return version


def checked_policy(policy: dict) -> dict:
    policy = copy.deepcopy(policy)
    try:
        validate_policy(policy)
    except PolicyError as exc:
        raise HTTPException(422, f"Invalid policy: {exc}") from exc
    return policy


def propose(db: Session, user: User, policy: dict, summary: str) -> PolicyVersion:
    policy = checked_policy(policy)
    current = active_version(db)
    if policy == current.policy:
        raise HTTPException(409, "The proposal is the same as the active policy")
    next_id = (db.scalar(select(PolicyVersion.id).order_by(PolicyVersion.id.desc()).limit(1)) or 0) + 1
    version = PolicyVersion(id=next_id, status="proposed", policy=policy, summary=summary, based_on=current.id,
                            preview=preview(policy, current.policy), proposed_by=user.username)
    db.add(version)
    audit(db, user.username, user.role, "policy.propose", "policy_version", next_id,
          {"based_on": current.id, "summary": summary})
    db.commit()
    return version


def approve(db: Session, version_id: int, user: User, note: str) -> PolicyVersion:
    version = _get(db, version_id)
    if version.status != "proposed":
        raise HTTPException(409, f"Version {version_id} is {version.status}, not waiting for approval")
    if version.proposed_by == user.username:
        raise HTTPException(403, "A different admin must approve a policy change")
    previous = db.scalar(select(PolicyVersion).where(PolicyVersion.status == "active"))
    if previous is not None:
        previous.status = "superseded"
    stamp = now()
    version.status, version.reviewed_by, version.reviewed_at = "active", user.username, stamp
    version.review_note, version.activated_at = note, stamp
    audit(db, user.username, user.role, "policy.approve", "policy_version", version.id,
          {"note": note, "proposed_by": version.proposed_by, "replaces": previous.id if previous else None})
    db.commit()
    clear_cache()
    return version


def reject(db: Session, version_id: int, user: User, note: str) -> PolicyVersion:
    """Turn a proposal down. When its own author does this, it is recorded as withdrawn."""
    version = _get(db, version_id)
    if version.status != "proposed":
        raise HTTPException(409, f"Version {version_id} is {version.status}, not waiting for approval")
    version.status = "withdrawn" if version.proposed_by == user.username else "rejected"
    version.reviewed_by, version.reviewed_at, version.review_note = user.username, now(), note
    audit(db, user.username, user.role, f"policy.{'withdraw' if version.status == 'withdrawn' else 'reject'}",
          "policy_version", version.id, {"note": note})
    db.commit()
    return version


def rollback(db: Session, version_id: int, user: User, reason: str) -> PolicyVersion:
    """Bring back a version that was approved before. It goes live at once:
    it already passed a second admin's review when it was first approved."""
    target = _get(db, version_id)
    if target.status != "superseded":
        raise HTTPException(409, f"Only a previously active version can be restored; version {version_id} is {target.status}")
    current = db.scalar(select(PolicyVersion).where(PolicyVersion.status == "active"))
    if current is not None:
        current.status = "superseded"
    target.status, target.activated_at = "active", now()
    audit(db, user.username, user.role, "policy.rollback", "policy_version", target.id,
          {"from": current.id if current else None, "to": target.id, "reason": reason})
    db.commit()
    clear_cache()
    return target


# ---------------------------------------------------------------------------
# Preview on replayed held-out transactions
# ---------------------------------------------------------------------------

_replay_lock = threading.Lock()
_replay: dict[str, dict] = {}


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def replay_sample() -> dict | None:
    """The demo replay (api/data/replay.csv), scored once per model version.

    Features are built in time order on top of the seeded recipient history,
    the same way the live feed builds them, so each row gets the score it
    would get when replayed into a fresh service.
    """
    scorer = get_scorer()
    with _replay_lock:
        if scorer.version in _replay:
            return _replay[scorer.version]
        settings = get_service_settings()
        rows = _read_csv(Path(settings.replay_path))
        if not rows:
            return None
        history: dict[str, tuple[list, list]] = {}
        for h in _read_csv(Path(settings.replay_history_path)):
            steps, amounts = history.setdefault(h["nameDest"], ([], []))
            steps.append(int(h["step"]))
            amounts.append(float(h["amount"]))
        txns, features = [], []
        for r in rows:
            txn = {"step": int(r["step"]), "type": r["type"], "nameOrig": r["nameOrig"], "nameDest": r["nameDest"],
                   **{k: float(r[k]) for k in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                                               "newbalanceDest")}}
            steps, amounts = history.setdefault(txn["nameDest"], ([], []))
            features.append(compute_online_features(
                history_steps=steps, history_amounts=amounts, step=txn["step"], type=txn["type"], amount=txn["amount"],
                old_balance_origin=txn["oldbalanceOrg"], new_balance_origin=txn["newbalanceOrig"],
                old_balance_destination=txn["oldbalanceDest"], new_balance_destination=txn["newbalanceDest"]))
            steps.append(txn["step"])
            amounts.append(txn["amount"])
            txns.append(txn)
        scored = scorer.score_frame(to_model_frame(features, scorer.base_columns),
                                    current_day=max(t["step"] for t in txns) // 24)
        sample = {
            "facts": [transaction_facts(t, f) for t, f in zip(txns, features, strict=True)],
            "tiers": scored["tier"].tolist(),
            "amounts": np.array([t["amount"] for t in txns]),
            "labels": np.array([int(r["actual_fraud"]) for r in rows]),
            "model_version": scorer.version,
            "source": Path(settings.replay_path).name,
        }
        _replay[scorer.version] = sample
        return sample


def evaluate(policy: dict, sample: dict, costs: dict | None = None) -> dict:
    """Decision counts, fraud caught and the cost of one policy on the sample.

    Costs follow the policy's assumptions: a fraud that is approved costs its
    amount, a blocked legitimate payment costs ``false_block``, and every
    step-up costs ``step_up``. A fraud that is stepped up counts as stopped
    (the fraudster is assumed not to have the customer's phone). ``costs``
    defaults to the policy's own.
    """
    decisions, rule_counts = [], {}
    for facts, tier in zip(sample["facts"], sample["tiers"], strict=True):
        hits = matching_rules(policy, facts)
        for h in hits:
            rule_counts[h["rule_id"]] = rule_counts.get(h["rule_id"], 0) + 1
        decisions.append(combine(tier, hits))
    decisions = np.array(decisions)
    y, amounts = sample["labels"].astype(bool), sample["amounts"]
    costs = costs or policy["costs"]
    missed = (decisions == "APPROVE") & y
    false_block = (decisions == "BLOCK") & ~y
    step_up = decisions == "STEP_UP"
    return {
        "counts": {d: int((decisions == d).sum()) for d in DECISIONS},
        "fraud": {"total": int(y.sum()), "blocked": int(((decisions == "BLOCK") & y).sum()),
                  "stepped_up": int((step_up & y).sum()), "approved": int(missed.sum()),
                  "amount_approved": float(amounts[missed].sum())},
        "legitimate": {"total": int((~y).sum()), "blocked": int(false_block.sum()),
                       "stepped_up": int((step_up & ~y).sum())},
        "rule_matches": rule_counts,
        "cost": float(amounts[missed].sum() + costs["false_block"] * false_block.sum() + costs["step_up"] * step_up.sum()),
    }


def preview(proposed: dict, active: dict) -> dict | None:
    """The proposed policy next to the active one on the replay sample, both
    priced with the proposed cost assumptions."""
    sample = replay_sample()
    if sample is None:
        return None
    before, after = evaluate(active, sample, proposed["costs"]), evaluate(proposed, sample)
    return {
        "rows": len(sample["tiers"]), "fraud_rows": int(sample["labels"].sum()), "source": sample["source"],
        "model_version": sample["model_version"],
        "note": ("Held-out transactions from days 14-16, chosen for the live demo (fraud is over-represented), "
                 "scored by the serving model. A guide to the direction and size of a change, not a new result."),
        "active": before, "proposed": after,
        "change": {"cost": after["cost"] - before["cost"],
                   **{d: after["counts"][d] - before["counts"][d] for d in DECISIONS}},
    }
