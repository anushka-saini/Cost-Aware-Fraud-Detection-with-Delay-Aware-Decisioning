"""Sink worker: decisions topic -> PostgreSQL.

Every decision becomes an assessment (so the Overview, monitoring and the
review queue count streamed traffic) and a stream_decisions row, which the
dashboard's live feed reads. ``event_id`` is unique, so a decision delivered
twice is stored once.

Streamed traffic has no customer to type a one-time code. The replay knows
which payments were fraud, so it stands in for the customer: a legitimate
payment's step-up is treated as passed, and any other step-up is held and
opens an analyst case, as a failed check does in the payments app.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service.core import audit
from fraud.service.db import AnalystCase, Assessment, SessionLocal, StreamDecision
from fraud.streaming.broker import Message
from fraud.streaming.events import DecisionEvent, parse_decision
from fraud.streaming.worker import Worker

ACTOR = "stream-scoring"


def outcome(event: DecisionEvent) -> str:
    """What happened to the payment: approved, blocked, verified or held."""
    if event.decision == "STEP_UP":
        return "verified" if event.label == 0 else "held"
    return "approved" if event.decision == "APPROVE" else "blocked"


def store_decisions(db: Session, events: list[DecisionEvent]) -> dict:
    """Write the decisions not stored yet. Returns how many were new and how many duplicates."""
    ids = [e.event_id for e in events]
    stored = set(db.scalars(select(StreamDecision.event_id).where(StreamDecision.event_id.in_(ids))))
    counts = {"stored": 0, "duplicates": 0, "cases": 0}
    for event in events:
        if event.event_id in stored:
            counts["duplicates"] += 1
            continue
        stored.add(event.event_id)
        model, txn = event.model, event.transaction
        assessment = Assessment(
            id=f"a-{uuid.uuid4().hex[:20]}", transaction_id=event.transaction_id, model_name=model["name"],
            model_version=model["version"], amount=txn.amount, raw_score=model["raw_score"],
            fraud_probability=model["fraud_probability"], anomaly_score=model["anomaly_score"], tier=model["tier"],
            supervised_tier=model["supervised_tier"], fallback_applied=model["fallback_applied"],
            t_review=model["thresholds"]["step_up"], t_block=model["thresholds"]["block"],
            reasons=event.model_reasons, features=event.features)
        db.add(assessment)
        db.flush()
        what = outcome(event)
        case_id = None
        if what == "held":
            case = AnalystCase(assessment_id=assessment.id, amount=txn.amount, fraud_probability=assessment.fraud_probability)
            db.add(case)
            db.flush()
            case_id = case.id
            counts["cases"] += 1
        db.add(StreamDecision(
            event_id=event.event_id, transaction_id=event.transaction_id, assessment_id=assessment.id, case_id=case_id,
            decision=event.decision, outcome=what, model_tier=model["tier"], model_version=model["version"],
            policy_version=event.policy_version, type=txn.type, amount=txn.amount,
            fraud_probability=assessment.fraud_probability, rule_hits=[h["rule_id"] for h in event.rule_hits],
            summary=event.summary, sent_at=event.sent_at, scored_at=event.scored_at, scoring_ms=event.scoring_ms))
        if event.decision != "APPROVE":
            audit(db, ACTOR, "system", f"stream.{event.decision.lower()}", "stream_decision", event.event_id,
                  {"amount": txn.amount, "fraud_probability": assessment.fraud_probability, "outcome": what,
                   "rules": [h["rule_id"] for h in event.rule_hits], "policy_version": event.policy_version,
                   "model_version": model["version"]})
        counts["stored"] += 1
    db.commit()
    return counts


class SinkWorker(Worker):
    name = "sink"

    def __init__(self, consumer, producer, *, dead_letter_topic: str, session_factory=SessionLocal, **options):
        super().__init__(consumer, producer, dead_letter_topic, **options)
        self.session_factory = session_factory
        self.counts.update({"stored": 0, "duplicates": 0, "cases": 0})

    def parse(self, value: bytes | None) -> DecisionEvent:
        return parse_decision(value)

    def handle(self, items: list[tuple[Message, DecisionEvent]]) -> None:
        with self.session_factory() as db:
            counts = store_decisions(db, [event for _, event in items])
        for key, value in counts.items():
            self.counts[key] += value
