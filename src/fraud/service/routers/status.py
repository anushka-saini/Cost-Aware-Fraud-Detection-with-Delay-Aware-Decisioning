"""GET /ops/status: what the dashboard's System status page shows.

Public: no secrets and no transaction data.
"""

import os
import time

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from fraud import __version__
from fraud.service.core import get_scorer, last_day, tier_counts
from fraud.service.db import AnalystCase, DriftReport, get_db, now
from fraud.service.demo import reset_schedule
from fraud.service.settings import (
    DEMO_ADMIN_PASSWORD,
    DEMO_ANALYST_PASSWORD,
    DEMO_APPROVER_PASSWORD,
    get_service_settings,
)

router = APIRouter(prefix="/ops", tags=["system"])
STARTED_AT = time.time()


def _database_check(db: Session) -> dict:
    started = time.perf_counter()
    try:
        db.execute(select(1))
        ok = True
    except SQLAlchemyError:
        ok = False
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return {"ok": ok, "backend": db.get_bind().dialect.name, "latency_ms": latency_ms}


def _monitoring(db: Session) -> dict | None:
    latest = db.scalar(select(DriftReport).order_by(DriftReport.created_at.desc()).limit(1))
    if latest is None:
        return None
    return {"period": latest.period, "status": latest.status, "checked_at": latest.created_at.isoformat()}


def _activity(db: Session) -> dict:
    open_cases = db.scalar(select(func.count()).select_from(AnalystCase).where(AnalystCase.status == "open"))
    scored_today = sum(tier_counts(db, since=last_day()).values())
    return {"transactions_scored_last_24h": scored_today, "open_cases": open_cases}


def _demo_accounts(settings) -> list[dict] | None:
    """Shown on the login page: in demo mode, or on a development machine that
    still uses the demo passwords. Never in production otherwise."""
    uses_demo_passwords = (settings.admin_password == DEMO_ADMIN_PASSWORD
                           and settings.analyst_password == DEMO_ANALYST_PASSWORD
                           and settings.approver_password == DEMO_APPROVER_PASSWORD)
    on_laptop = settings.environment == "development" and uses_demo_passwords
    if not (settings.demo_mode or on_laptop):
        return None
    return [
        {"username": settings.analyst_username, "password": settings.analyst_password, "role": "analyst"},
        {"username": settings.admin_username, "password": settings.admin_password, "role": "admin"},
        {"username": settings.approver_username, "password": settings.approver_password, "role": "admin"},
    ]


@router.get("/status")
def service_status(db: Session = Depends(get_db)):
    settings = get_service_settings()
    scorer = get_scorer()
    database = _database_check(db)
    database_ok = database["ok"]
    model = {
        "name": scorer.name,
        "version": scorer.version,
        "thresholds": {"t_review": scorer.t_review, "t_block": scorer.t_block},
        "feature_count": len(scorer.feature_columns),
        "train_days": scorer.bundle.get("train_days"),
        "created_at": scorer.bundle.get("created_at"),
    }
    return {
        "status": "ok" if database_ok else "degraded",
        "checked_at": now().isoformat(),
        "api_version": __version__,
        "environment": settings.environment,
        "demo_mode": settings.demo_mode,
        "uptime_seconds": round(time.time() - STARTED_AT),
        "worker_pid": os.getpid(),
        "model": model,
        "database": database,
        "monitoring": _monitoring(db) if database_ok else None,
        "activity": _activity(db) if database_ok else None,
        "demo_accounts": _demo_accounts(settings),
        "demo_reset": reset_schedule(db) if database_ok else None,
    }
