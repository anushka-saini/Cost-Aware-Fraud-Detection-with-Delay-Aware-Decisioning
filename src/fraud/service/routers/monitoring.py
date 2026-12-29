"""Drift and live operating rates: /ops/monitoring."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud.service.core import tier_counts
from fraud.service.db import Decision, DriftReport, User, get_db
from fraud.service.security import any_user

router = APIRouter(prefix="/ops/monitoring", tags=["monitoring"])


def drift_reports(db: Session) -> list[dict]:
    return [r.report for r in db.scalars(select(DriftReport).order_by(DriftReport.id))]


def drift_status(reports: list[dict]) -> str:
    """The worst status of any report: alert, then warning, else ok; no_reports when there are none."""
    statuses = {r["status"] for r in reports}
    if "alert" in statuses:
        return "alert"
    if "warning" in statuses:
        return "warning"
    return "ok" if statuses else "no_reports"


def live_rates(db: Session) -> dict:
    counts = tier_counts(db)
    total = sum(counts.values())
    customer = select(func.count()).select_from(Decision).where(Decision.actor_role == "customer")
    choices = db.scalar(customer) or 0
    proceeded = db.scalar(customer.where(Decision.action == "proceed")) or 0
    return {
        "assessments": total,
        "tier_counts": counts,
        "review_rate": counts["REVIEW"] / total if total else None,
        "block_rate": counts["BLOCK"] / total if total else None,
        "customer_decisions": choices,
        "override_rate": proceeded / choices if choices else None,
    }


@router.get("/drift")
def monitoring_drift(db: Session = Depends(get_db), user: User = Depends(any_user)):
    """Drift reports written by scripts/monitoring.py, plus live operating rates."""
    reports = drift_reports(db)
    return {"status": drift_status(reports), "reports": reports, "live": live_rates(db)}
