"""Business KPIs for the Overview page: /ops/kpis."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from fraud.service.db import User, get_db
from fraud.service.decisions import business_kpis
from fraud.service.security import any_user

router = APIRouter(prefix="/ops", tags=["kpis"])


@router.get("/kpis")
def kpis(db: Session = Depends(get_db), user: User = Depends(any_user)):
    """Fraud loss prevented, money at risk in the queue, step-up rate,
    false-block rate, analyst workload and p95 decision time."""
    return business_kpis(db)
