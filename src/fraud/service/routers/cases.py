"""The review queue: /ops/cases."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from fraud.features import to_model_frame
from fraud.service import schemas
from fraud.service.core import SqlHistoryStore, audit, get_scorer
from fraud.service.db import (
    AnalystCase,
    Assessment,
    AuditLog,
    CaseNote,
    Decision,
    FeedbackLabel,
    Transaction,
    User,
    as_utc,
    get_db,
    now,
)
from fraud.service.decisions import on_case_decided
from fraud.service.routers.audit_log import audit_row
from fraud.service.security import any_user

router = APIRouter(prefix="/ops/cases", tags=["cases"])

CASE_SORTS = {
    "risk": AnalystCase.fraud_probability.desc(),
    "amount": AnalystCase.amount.desc(),
    "age": AnalystCase.opened_at.asc(),
    "newest": AnalystCase.opened_at.desc(),
}
DECISION_STATUS = {"approve": "approved", "decline": "declined", "escalate": "escalated"}


def _case_row(case: AnalystCase) -> dict:
    a, t = case.assessment, case.assessment.transaction
    age = as_utc(case.closed_at or now()) - as_utc(case.opened_at)
    return {
        "id": case.id,
        "status": case.status,
        "amount": case.amount,
        "fraud_probability": case.fraud_probability,
        "anomaly_score": a.anomaly_score,
        "tier": a.tier,
        "fallback_applied": a.fallback_applied,
        "opened_at": case.opened_at.isoformat(),
        "closed_at": case.closed_at.isoformat() if case.closed_at else None,
        "decided_by": case.decided_by,
        "assessment_id": a.id,
        "reasons": a.reasons,
        "type": t.type if t else None,
        "step": t.step if t else None,
        "name_orig": t.name_orig if t else None,
        "name_dest": t.name_dest if t else None,
        "age_seconds": age.total_seconds(),
    }


def _get_case(db: Session, case_id: int) -> AnalystCase:
    case = db.get(AnalystCase, case_id)
    if case is None:
        raise HTTPException(404, "Case not found")
    return case


@router.get("")
def list_cases(status: str | None = Query(default="open", description="open, approved, declined, escalated or all"),
               sort: str = Query(default="risk", description="risk, amount, age or newest"),
               min_amount: float | None = None, type: str | None = None, q: str | None = None,
               limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0),
               db: Session = Depends(get_db), user: User = Depends(any_user)):
    if sort not in CASE_SORTS:
        raise HTTPException(422, f"sort must be one of {sorted(CASE_SORTS)}")
    query = select(AnalystCase).join(Assessment).outerjoin(Transaction, Assessment.transaction_id == Transaction.id)
    if status and status != "all":
        query = query.where(AnalystCase.status == status)
    if min_amount is not None:
        query = query.where(AnalystCase.amount >= min_amount)
    if type:
        query = query.where(Transaction.type == type)
    if q:
        # autoescape: "_" and "%" in the search text match themselves, not any character.
        query = query.where(or_(Transaction.name_dest.contains(q, autoescape=True),
                                Transaction.name_orig.contains(q, autoescape=True),
                                AnalystCase.assessment_id.contains(q, autoescape=True)))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    cases = db.scalars(query.order_by(CASE_SORTS[sort], AnalystCase.id).limit(limit).offset(offset)).all()
    counts = dict(db.execute(select(AnalystCase.status, func.count()).group_by(AnalystCase.status)).all())
    return {"total": total, "limit": limit, "offset": offset, "counts_by_status": counts,
            "cases": [_case_row(c) for c in cases]}


def _explanation(scorer, features: dict) -> dict | None:
    try:
        return scorer.explain(to_model_frame([features], scorer.base_columns))
    except Exception:       # features stored by an older model version may not match the active one
        return None


def _recipient_history(db: Session, t: Transaction) -> list[dict]:
    earlier = SqlHistoryStore(db).recent(t.name_dest, limit=20, before_id=t.id)
    return [{"transaction_id": h.id, "step": h.step, "type": h.type, "amount": h.amount, "name_orig": h.name_orig}
            for h in earlier]


def _similar_cases(db: Session, case: AnalystCase, t: Transaction) -> list[dict]:
    """Up to five closed cases of the same type, half to twice the amount, closest in probability."""
    query = (select(AnalystCase)
             .join(Assessment)
             .join(Transaction, Assessment.transaction_id == Transaction.id)
             .where(AnalystCase.id != case.id,
                    AnalystCase.status != "open",
                    Transaction.type == t.type,
                    AnalystCase.amount.between(case.amount * 0.5, case.amount * 2))
             .order_by(func.abs(AnalystCase.fraud_probability - case.fraud_probability))
             .limit(5))
    return [{"id": c.id, "status": c.status, "amount": c.amount, "fraud_probability": c.fraud_probability,
             "decided_by": c.decided_by} for c in db.scalars(query)]


def _transaction_row(t: Transaction | None) -> dict | None:
    if t is None:
        return None
    return {"id": t.id, "step": t.step, "type": t.type, "amount": t.amount, "name_orig": t.name_orig,
            "name_dest": t.name_dest, "old_balance_orig": t.old_balance_orig, "new_balance_orig": t.new_balance_orig,
            "old_balance_dest": t.old_balance_dest, "new_balance_dest": t.new_balance_dest}


def _scores(a: Assessment, scorer) -> dict:
    return {"fraud_probability": a.fraud_probability, "raw_score": a.raw_score, "anomaly_score": a.anomaly_score,
            "t_review": a.t_review, "t_block": a.t_block, "supervised_tier": a.supervised_tier,
            "fallback_applied": a.fallback_applied, "model_version": a.model_version,
            "anomaly_review_threshold": scorer.staleness.get("anomaly_review_threshold")}


def _audit_trail(db: Session, case: AnalystCase) -> list[dict]:
    about_case = (AuditLog.entity_type == "case") & (AuditLog.entity_id == str(case.id))
    about_assessment = (AuditLog.entity_type == "assessment") & (AuditLog.entity_id == case.assessment.id)
    entries = db.scalars(select(AuditLog).where(or_(about_case, about_assessment)).order_by(AuditLog.id))
    return [audit_row(e) for e in entries]


@router.get("/{case_id}")
def case_detail(case_id: int, db: Session = Depends(get_db), user: User = Depends(any_user)):
    case = _get_case(db, case_id)
    a, t = case.assessment, case.assessment.transaction
    scorer = get_scorer()
    decisions = db.scalars(select(Decision).where(Decision.assessment_id == a.id).order_by(Decision.id)).all()
    return {
        **_case_row(case),
        "transaction": _transaction_row(t),
        "scores": _scores(a, scorer),
        "features": a.features,
        "explanation": _explanation(scorer, a.features),
        "recipient_history": _recipient_history(db, t) if t is not None else [],
        "similar_cases": _similar_cases(db, case, t) if t is not None else [],
        "notes": [_note_row(n) for n in case.notes],
        "decisions": [_decision_row(d) for d in decisions],
        "audit_trail": _audit_trail(db, case),
    }


def _note_row(n: CaseNote) -> dict:
    return {"author": n.author, "note": n.note, "created_at": n.created_at.isoformat()}


def _decision_row(d: Decision) -> dict:
    return {"actor": d.actor, "role": d.actor_role, "action": d.action, "note": d.note,
            "created_at": d.created_at.isoformat()}


def _decide(db: Session, case: AnalystCase, action: str, note: str, user: User):
    if case.status not in ("open", "escalated"):
        raise HTTPException(409, f"Case {case.id} is already {case.status}")
    if case.status == "escalated" and user.role != "admin":
        raise HTTPException(403, "An escalated case can only be resolved by an admin")
    if case.status == "escalated" and action == "escalate":
        raise HTTPException(409, f"Case {case.id} is already escalated")
    a = case.assessment
    case.status = DECISION_STATUS[action]
    case.decided_by = user.username
    case.closed_at = None if action == "escalate" else now()
    db.add(Decision(assessment_id=a.id, actor=user.username, actor_role=user.role, action=action, note=note))
    db.add(CaseNote(case_id=case.id, author=user.username, note=f"[{action}] {note}"))
    label = None
    if action in ("approve", "decline") and a.transaction is not None:
        # The analyst's verdict becomes a training label once it has matured.
        label = FeedbackLabel(
            transaction_id=str(a.transaction_id),
            is_fraud=int(action == "decline"),
            source="analyst",
            transaction_step=a.transaction.step,
            decided_step=a.transaction.step,
            note=note,
        )
        db.add(label)
    on_case_decided(db, a.id, action)          # settles a payment held after a failed step-up
    detail = {
        "note": note,
        "assessment_id": a.id,
        "amount": case.amount,
        "fraud_probability": case.fraud_probability,
        "label_recorded": label is not None,
    }
    audit(db, user.username, user.role, f"case.{action}", "case", case.id, detail)


@router.post("/{case_id}/decision")
def decide_case(case_id: int, body: schemas.CaseDecision, db: Session = Depends(get_db),
                user: User = Depends(any_user)):
    case = _get_case(db, case_id)
    _decide(db, case, body.action, body.note, user)
    db.commit()
    return {"status": case.status, "case_id": case.id, "decided_by": user.username}


@router.post("/bulk-decision")
def decide_cases(body: schemas.BulkCaseDecision, db: Session = Depends(get_db), user: User = Depends(any_user)):
    done, failed = [], []
    for case_id in body.case_ids:
        case = db.get(AnalystCase, case_id)
        if case is None:
            failed.append({"case_id": case_id, "error": "not found"})
            continue
        try:
            _decide(db, case, body.action, body.note, user)
            done.append(case_id)
        except HTTPException as exc:
            failed.append({"case_id": case_id, "error": exc.detail})
    db.commit()
    return {"decided": done, "failed": failed}


@router.post("/{case_id}/notes")
def add_note(case_id: int, body: schemas.CaseNoteIn, db: Session = Depends(get_db), user: User = Depends(any_user)):
    case = _get_case(db, case_id)
    db.add(CaseNote(case_id=case.id, author=user.username, note=body.note))
    audit(db, user.username, user.role, "case.note", "case", case.id, {"note": body.note})
    db.commit()
    return {"status": "added"}
