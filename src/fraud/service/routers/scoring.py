"""Scoring for the dashboard and the backup demo: /ops/score, /ops/explain,
/ops/history and /ops/customer-choices.

Payment apps use POST /v1/decisions instead, which adds the policy rules,
step-up and idempotency. These endpoints need no sign-in, as before.
"""

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.features import hour_sin_cos, to_model_frame
from fraud.service import schemas
from fraud.service.core import assessment_response, audit, get_scorer, score_raw
from fraud.service.db import Assessment, Decision, Transaction, get_db, now

router = APIRouter(prefix="/ops", tags=["scoring"])


@router.post("/score")
def score(txn: schemas.RawTransaction, db: Session = Depends(get_db)):
    """Score a raw transaction. Recipient-history features are computed from
    the transactions this service has already stored, then the transaction
    itself is added to that history."""
    assessment = score_raw(db, txn.model_dump())
    extra = {"features": assessment.features, "transaction_id": assessment.transaction_id}
    return assessment_response(assessment, extra)


@router.post("/explain")
def explain(txn: schemas.FeatureTransaction):
    """Probability and signed SHAP contribution of every feature, for features
    typed in by hand (the Explainability page). Stores nothing."""
    scorer = get_scorer()
    row_dict = txn.model_dump()
    hour = row_dict["step"] if row_dict["step"] is not None else now().hour
    row_dict["hour_sin"], row_dict["hour_cos"] = (float(v) for v in hour_sin_cos(hour))
    row = to_model_frame([row_dict], scorer.base_columns)
    scored = scorer.score_frame(row).iloc[0]
    return {"fraud_probability": float(scored["fraud_probability"]), "raw_score": float(scored["raw_score"]),
            **scorer.explain(row)}


@router.post("/history")
def record_history(record: schemas.HistoryRecord, db: Session = Depends(get_db)):
    """Add a past transaction to the recipient history without scoring it."""
    db.add(Transaction(step=record.step, amount=record.amount, name_dest=record.nameDest, source="history"))
    db.commit()
    return {"status": "recorded"}


@router.post("/customer-choices")
def record_customer_choice(entry: schemas.ConfirmDecision, db: Session = Depends(get_db)):
    """The customer's own choice after a warning: proceed anyway, or cancel."""
    assessment = db.get(Assessment, entry.assessment_id)
    if assessment is None:
        return {"error": "Unknown or expired assessment_id"}
    earlier = select(Decision).where(Decision.assessment_id == assessment.id, Decision.actor_role == "customer")
    if db.scalar(earlier) is not None:
        return {"error": "A decision is already recorded for this assessment_id"}
    action = "proceed" if entry.user_proceeded else "cancel"
    db.add(Decision(assessment_id=assessment.id, actor="customer", actor_role="customer", action=action))
    audit(db, "customer", "customer", f"customer.{action}", "assessment", assessment.id,
          {"tier": assessment.tier, "amount": assessment.amount})
    db.commit()
    return {"status": "logged"}


@router.get("/customer-choices")
def customer_choices(db: Session = Depends(get_db)):
    """Every proceed / cancel choice, oldest first."""
    query = (select(Decision, Assessment)
             .join(Assessment, Decision.assessment_id == Assessment.id)
             .where(Decision.actor_role == "customer")
             .order_by(Decision.id))
    rows = [{"timestamp": decision.created_at.isoformat(),
             "assessment_id": assessment.id,
             "tier": assessment.tier,
             "fraud_probability": assessment.fraud_probability,
             "user_proceeded": decision.action == "proceed",
             "amount": assessment.amount}
            for decision, assessment in db.execute(query).all()]
    return {"exists": bool(rows), "rows": rows}
