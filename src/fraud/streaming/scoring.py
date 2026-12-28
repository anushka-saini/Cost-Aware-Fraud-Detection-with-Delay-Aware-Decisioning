"""Scoring worker: transactions topic -> decisions topic.

It decides exactly as POST /v1/decisions does: the same feature store, the
same scorer and thresholds, the same policy and the same rules
(``core.evaluate`` and ``decisions.payment_outcome``). Each transaction is
stored as recipient history under its event id before its decision is sent,
so a message read again after a crash finds its own row, sees the same
history and gets the same decision.
"""

import time
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service.core import evaluate, follow_active_version, get_scorer, stored_features, stored_reasons
from fraud.service.db import SessionLocal, Transaction
from fraud.service.decisions import payment_outcome
from fraud.service.policy import active_version
from fraud.streaming.broker import Message
from fraud.streaming.events import TransactionEvent, encode, parse_transaction
from fraud.streaming.worker import Worker


def _number(value):
    return value.item() if hasattr(value, "item") else value


def store_transactions(db: Session, events: list[TransactionEvent]) -> list[Transaction]:
    """The stored row for each event, inserting the ones not seen before."""
    ids = [e.event_id for e in events]
    rows = {t.event_id: t for t in db.scalars(select(Transaction).where(Transaction.event_id.in_(ids)))}
    for event in events:
        if event.event_id in rows:
            continue
        txn = event.transaction
        rows[event.event_id] = Transaction(
            step=txn.step, type=txn.type, amount=txn.amount, name_orig=txn.nameOrig, name_dest=txn.nameDest,
            old_balance_orig=txn.oldbalanceOrg, new_balance_orig=txn.newbalanceOrig, old_balance_dest=txn.oldbalanceDest,
            new_balance_dest=txn.newbalanceDest, source="traffic", true_label=event.label, event_id=event.event_id)
        db.add(rows[event.event_id])
    db.flush()
    return [rows[i] for i in ids]


def recipient_histories(db: Session, rows: list[Transaction]) -> list[tuple[list, list]]:
    """For each row, the (steps, amounts) of every earlier transaction to the
    same recipient: what SqlHistoryStore.get(destination, before_id) returns,
    read with one query for the whole batch."""
    recipients = {r.name_dest for r in rows}
    by_recipient = defaultdict(list)
    query = (select(Transaction.id, Transaction.name_dest, Transaction.step, Transaction.amount)
             .where(Transaction.name_dest.in_(recipients)).order_by(Transaction.id))
    for row_id, destination, step, amount in db.execute(query):
        by_recipient[destination].append((row_id, step, amount))
    histories = []
    for row in rows:
        earlier = [(s, a) for i, s, a in by_recipient[row.name_dest] if i < row.id]
        histories.append(([s for s, _ in earlier], [a for _, a in earlier]))
    return histories


def decide_events(db: Session, events: list[TransactionEvent]) -> list[dict]:
    """Decide on a batch of events and return the decisions-topic messages."""
    started = time.perf_counter()
    follow_active_version(db)
    scorer = get_scorer()
    policy = active_version(db)
    rows = store_transactions(db, events)
    txns = [e.transaction.model_dump() for e in events]
    evaluations = evaluate(scorer, txns, recipient_histories(db, rows))
    db.commit()
    scored_at = datetime.now(UTC)
    scoring_ms = round((time.perf_counter() - started) * 1000 / len(events), 3)

    decisions = []
    for event, row, txn, result in zip(events, rows, txns, evaluations, strict=True):
        scored = result.scored
        probability = float(scored["fraud_probability"])
        features = stored_features(result.features)
        reasons = stored_reasons(scored, result.reasons)
        outcome = payment_outcome(policy.policy, txn, scored["tier"], probability, features, reasons,
                                  scorer.t_review, scorer.t_block)
        decisions.append({
            "event_id": event.event_id, "transaction_id": row.id, "sent_at": event.sent_at,
            "scored_at": scored_at.isoformat(), "scoring_ms": scoring_ms, "transaction": txn, "label": event.label,
            **outcome, "policy_version": policy.id,
            "model": {"name": scorer.name, "version": scorer.version, "tier": scored["tier"],
                      "supervised_tier": scored["supervised_tier"], "raw_score": float(scored["raw_score"]),
                      "fraud_probability": probability,
                      "anomaly_score": float(scored["anomaly_score"]) if "anomaly_score" in scored else None,
                      "fallback_applied": bool(scored["fallback_applied"]), "model_stale": bool(scored["model_stale"]),
                      "thresholds": {"step_up": scorer.t_review, "block": scorer.t_block}},
            "model_reasons": reasons,
            "features": {k: _number(v) for k, v in features.items()},
        })
    return decisions


class ScoringWorker(Worker):
    name = "scoring"

    def __init__(self, consumer, producer, *, decisions_topic: str, dead_letter_topic: str, session_factory=SessionLocal,
                 **options):
        super().__init__(consumer, producer, dead_letter_topic, **options)
        self.decisions_topic = decisions_topic
        self.session_factory = session_factory

    def parse(self, value: bytes | None) -> TransactionEvent:
        return parse_transaction(value)

    def handle(self, items: list[tuple[Message, TransactionEvent]]) -> None:
        with self.session_factory() as db:
            decisions = decide_events(db, [event for _, event in items])
        for decision in decisions:
            self.producer.send(self.decisions_topic, encode(decision), key=decision["event_id"].encode())
        self.producer.flush()          # before the offsets are committed
