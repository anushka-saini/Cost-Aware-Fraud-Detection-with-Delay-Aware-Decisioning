"""Outcome labels for retraining: /ops/labels."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.labels import SOURCE_PRIORITY
from fraud.service import schemas
from fraud.service.core import audit
from fraud.service.db import FeedbackLabel, User, get_db
from fraud.service.security import any_user
from fraud.service.settings import get_service_settings

router = APIRouter(prefix="/ops/labels", tags=["labels"])


def _usable_from(label: FeedbackLabel, maturity_days: float) -> int:
    """The first step at which retraining may use the label."""
    matured_at = int(label.transaction_step + maturity_days * 24)
    return max(label.decided_step, matured_at)


@router.post("")
def add_label(entry: schemas.FeedbackLabelIn, db: Session = Depends(get_db), user: User = Depends(any_user)):
    """Store an outcome with both timestamps. Retraining only uses it once it has matured."""
    if entry.decided_step < entry.transaction_step:
        raise HTTPException(422, "decided_step is before transaction_step")
    label = FeedbackLabel(
        transaction_id=entry.transaction_id,
        is_fraud=int(entry.is_fraud),
        source=entry.source,
        transaction_step=entry.transaction_step,
        decided_step=entry.decided_step,
        note=entry.note,
    )
    db.add(label)
    audit(db, user.username, user.role, "label.add", "transaction", entry.transaction_id,
          {"is_fraud": entry.is_fraud, "source": entry.source})
    db.commit()
    maturity = get_service_settings().label_maturity_days
    return {"status": "stored", "label_maturity_days": maturity,
            "usable_for_training_from_step": _usable_from(label, maturity)}


@router.get("")
def list_labels(as_of_step: int | None = None, db: Session = Depends(get_db), user: User = Depends(any_user)):
    maturity = get_service_settings().label_maturity_days
    rows = []
    for label in db.scalars(select(FeedbackLabel).order_by(FeedbackLabel.id)):
        usable = _usable_from(label, maturity)
        rows.append({
            "transaction_id": label.transaction_id,
            "is_fraud": bool(label.is_fraud),
            "source": label.source,
            "source_priority": SOURCE_PRIORITY[label.source],
            "transaction_step": label.transaction_step,
            "decided_step": label.decided_step,
            "note": label.note,
            "usable_for_training_from_step": usable,
            "mature": None if as_of_step is None else usable <= as_of_step,
        })
    return {"label_maturity_days": maturity, "as_of_step": as_of_step, "rows": rows}
