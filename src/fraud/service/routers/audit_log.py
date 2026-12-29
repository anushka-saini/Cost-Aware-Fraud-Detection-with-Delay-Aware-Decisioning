"""The audit log: /ops/audit and its CSV export."""

import csv
import io
import json

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from fraud.service.db import AuditLog, User, get_db
from fraud.service.security import any_user

router = APIRouter(prefix="/ops/audit", tags=["audit"])
CSV_COLUMNS = ["id", "at", "actor", "role", "action", "entity_type", "entity_id", "detail", "request_id"]


def audit_row(e: AuditLog) -> dict:
    return {"id": e.id, "at": e.at.isoformat(), "actor": e.actor, "role": e.role, "action": e.action,
            "entity_type": e.entity_type, "entity_id": e.entity_id, "detail": e.detail, "request_id": e.request_id}


def _filtered(actor, action, entity_type, q):
    query = select(AuditLog)
    if actor:
        query = query.where(AuditLog.actor == actor)
    if action:
        query = query.where(AuditLog.action.like(f"{action}%"))
    if entity_type:
        query = query.where(AuditLog.entity_type == entity_type)
    if q:
        # autoescape: "_" and "%" in the search text match themselves, not any character.
        query = query.where(or_(AuditLog.entity_id.contains(q, autoescape=True),
                                AuditLog.actor.contains(q, autoescape=True),
                                AuditLog.action.contains(q, autoescape=True)))
    return query


@router.get("")
def audit_log(actor: str | None = None, action: str | None = None, entity_type: str | None = None,
              q: str | None = None,
              limit: int = Query(default=100, ge=1, le=1000),
              offset: int = Query(default=0, ge=0),
              db: Session = Depends(get_db), user: User = Depends(any_user)):
    query = _filtered(actor, action, entity_type, q)
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(AuditLog.id.desc()).limit(limit).offset(offset)).all()
    actions = list(db.scalars(select(AuditLog.action).distinct().order_by(AuditLog.action)))
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "actions": actions,
        "rows": [audit_row(e) for e in rows],
    }


@router.get("/export.csv")
def audit_export(actor: str | None = None, action: str | None = None, entity_type: str | None = None,
                 q: str | None = None, db: Session = Depends(get_db), user: User = Depends(any_user)):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    for e in db.scalars(_filtered(actor, action, entity_type, q).order_by(AuditLog.id)):
        writer.writerow([e.id, e.at.isoformat(), e.actor, e.role, e.action, e.entity_type, e.entity_id,
                         json.dumps(e.detail), e.request_id])
    buffer.seek(0)
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=audit_log.csv"})
