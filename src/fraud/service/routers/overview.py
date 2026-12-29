"""The Overview page: /ops/overview."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud.service.core import get_scorer, last_day, tier_counts
from fraud.service.db import AnalystCase, Assessment, AuditLog, User, as_utc, get_db, now
from fraud.service.routers.audit_log import audit_row
from fraud.service.routers.monitoring import drift_reports, drift_status, live_rates
from fraud.service.security import any_user

router = APIRouter(prefix="/ops", tags=["monitoring"])

TIERS = ("ALLOW", "REVIEW", "BLOCK")
NOTABLE_EVENTS = ["assessment.block", "case.escalate", "model.activate", "thresholds.propose"]


def _tier_mix(db: Session) -> list[dict]:
    """Tier counts in 24 equal buckets of assessments, oldest first (wall-clock
    buckets mean nothing for a replay)."""
    tiers = db.scalars(select(Assessment.tier).order_by(Assessment.created_at, Assessment.id)).all()
    bucket = max(1, len(tiers) // 24)
    mix = []
    for start in range(0, len(tiers), bucket):
        chunk = tiers[start:start + bucket]
        mix.append({"from": start + 1, "to": start + len(chunk), **{tier: chunk.count(tier) for tier in TIERS}})
    return mix


def _scored_by_hour(db: Session) -> list[int]:
    """Transactions scored in each of the last 24 hours, oldest first (for the sparkline)."""
    since = last_day()
    stamps = db.scalars(select(Assessment.created_at).where(Assessment.created_at >= since)).all()
    by_hour = [0] * 24
    for stamp in stamps:
        hour = int((as_utc(stamp) - since).total_seconds() // 3600)
        by_hour[min(23, hour)] += 1
    return by_hour


def _count_cases(db: Session, status: str) -> int:
    return db.scalar(select(func.count()).select_from(AnalystCase).where(AnalystCase.status == status)) or 0


@router.get("/overview")
def overview(db: Session = Depends(get_db), user: User = Depends(any_user)):
    scorer = get_scorer()
    today = tier_counts(db, since=last_day())
    total_today = sum(today.values())
    oldest = db.scalar(select(func.min(AnalystCase.opened_at)).where(AnalystCase.status == "open"))
    live = live_rates(db)
    reports = drift_reports(db)
    alerts = [{"source": "drift", "period": r["period"], **a} for r in reports for a in r["alerts"]]
    recent = db.scalars(select(AuditLog)
                        .where(AuditLog.action.in_(NOTABLE_EVENTS))
                        .order_by(AuditLog.id.desc())
                        .limit(10)).all()
    kpis = {
        "scored_last_24h": total_today,
        "scored_total": live["assessments"],
        "block_rate": today["BLOCK"] / total_today if total_today else None,
        "review_rate": today["REVIEW"] / total_today if total_today else None,
        "review_queue": _count_cases(db, "open"),
        "escalated": _count_cases(db, "escalated"),
        "oldest_open_case_seconds": (now() - as_utc(oldest)).total_seconds() if oldest else None,
        "override_rate": live["override_rate"],
        "active_model": {"name": scorer.name, "version": scorer.version},
        "drift_status": drift_status(reports),
    }
    return {
        "kpis": kpis,
        "scored_by_hour": _scored_by_hour(db),
        "tier_mix": _tier_mix(db),
        "drift_alerts": alerts,
        "recent_events": [audit_row(e) for e in recent],
    }
