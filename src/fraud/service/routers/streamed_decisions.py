"""Company traffic: the decisions the streaming workers stored, /ops/stream.

The sink worker (python -m fraud.streaming sink) writes every streamed
decision to stream_decisions; the dashboard's live feed polls these two
endpoints. WS /ops/stream (routers/replay_feed.py) is the demo replay used
where no broker runs.
"""

from collections import Counter
from datetime import timedelta

import numpy as np
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud.service.db import StreamDecision, Transaction, get_db, now
from fraud.service.security import any_user

router = APIRouter(prefix="/ops/stream", tags=["streaming"], dependencies=[Depends(any_user)])

# Traffic counts as live while the newest decision is at most this old.
ACTIVE_SECONDS = 30


def _row(decision: StreamDecision, txn: Transaction) -> dict:
    return {
        "id": decision.id,
        "event_id": decision.event_id,
        "decision": decision.decision,
        "outcome": decision.outcome,
        "case_id": decision.case_id,
        "assessment_id": decision.assessment_id,
        "fraud_probability": decision.fraud_probability,
        "model_tier": decision.model_tier,
        "rule_hits": decision.rule_hits or [],
        "summary": decision.summary,
        "type": decision.type,
        "amount": decision.amount,
        "name_dest": txn.name_dest,
        "step": txn.step,
        "actual_fraud": txn.true_label,
        "sent_at": decision.sent_at,
        "stored_at": decision.stored_at,
        "send_to_stored_ms": _latency_ms(decision),
    }


def _latency_ms(decision: StreamDecision) -> float | None:
    if decision.sent_at is None or decision.stored_at is None:
        return None
    return (decision.stored_at - decision.sent_at).total_seconds() * 1000


@router.get("/decisions")
def streamed_decisions(after: int | None = Query(None, description="only decisions with a larger id"),
                       limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)):
    """Newest first. Without ``after``, the latest ``limit`` decisions."""
    query = (select(StreamDecision, Transaction)
             .join(Transaction, Transaction.id == StreamDecision.transaction_id)
             .order_by(StreamDecision.id.desc())
             .limit(limit))
    if after is not None:
        query = query.where(StreamDecision.id > after)
    rows = [_row(decision, txn) for decision, txn in db.execute(query)]
    last_id = rows[0]["id"] if rows else after
    return {"decisions": rows, "last_id": last_id}


@router.get("/summary")
def stream_summary(window: int = Query(60, ge=5, le=3600, description="seconds to summarise"),
                   db: Session = Depends(get_db)):
    """Rate, decision mix and send-to-stored time over the last ``window`` seconds."""
    total = db.scalar(select(func.count()).select_from(StreamDecision))
    last_stored_at = db.scalar(select(func.max(StreamDecision.stored_at)))
    cutoff = now() - timedelta(seconds=window)
    recent = db.execute(
        select(StreamDecision.decision, StreamDecision.outcome, StreamDecision.sent_at, StreamDecision.stored_at,
               Transaction.true_label)
        .join(Transaction, Transaction.id == StreamDecision.transaction_id)
        .where(StreamDecision.stored_at >= cutoff)
    ).all()

    latencies = [(r.stored_at - r.sent_at).total_seconds() * 1000 for r in recent if r.sent_at is not None]
    fraud = [r for r in recent if r.true_label == 1]
    active = last_stored_at is not None and (now() - last_stored_at).total_seconds() <= ACTIVE_SECONDS
    return {
        "total": total,
        "last_stored_at": last_stored_at,
        "active": active,
        "window_seconds": window,
        "window": {
            "decisions": len(recent),
            "per_second": len(recent) / window,
            "by_decision": dict(Counter(r.decision for r in recent)),
            "by_outcome": dict(Counter(r.outcome for r in recent)),
            "fraud_seen": len(fraud),
            "fraud_flagged": sum(r.decision != "APPROVE" for r in fraud),
            "send_to_stored_ms": {
                "p50": float(np.percentile(latencies, 50)) if latencies else None,
                "p95": float(np.percentile(latencies, 95)) if latencies else None,
            },
        },
    }
