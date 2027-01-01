"""IEEE-CIS model v2's replay, review queue, cases and simulator scores: /ops/ieee-cis.

Only on a computer with the data: the public demo answers 403 with the reason
(Kaggle's competition rules do not allow sharing the data or anything built
from its rows). See fraud/service/ieee_cis_local.py.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from fraud.service.db import User
from fraud.service.security import any_user
from fraud.service.settings import get_service_settings

router = APIRouter(prefix="/ops/ieee-cis", tags=["ieee-cis"])


class CaseDecision(BaseModel):
    action: str = Field(pattern="^(approve|decline|escalate)$")
    note: str = Field(min_length=1, max_length=2000)


def _local():
    from fraud.service.ieee_cis_local import LICENCE_NOTE, local, missing_files

    if get_service_settings().demo_mode:
        raise HTTPException(403, LICENCE_NOTE)
    service = local()
    missing = missing_files(service.config)
    if missing:
        raise HTTPException(503, f"IEEE-CIS model v2 needs these files on this computer: {', '.join(missing)}")
    return service


@router.get("/status")
def status(user: User = Depends(any_user)):
    """Whether the IEEE-CIS replay can run here, and if not, why."""
    from fraud.service.ieee_cis_local import LICENCE_NOTE, local, missing_files

    if get_service_settings().demo_mode:
        return {"available": False, "reason": LICENCE_NOTE}
    missing = missing_files(local().config)
    if missing:
        return {"available": False, "reason": f"Missing on this computer: {', '.join(missing)}"}
    return {"available": True, "loaded": local()._loaded is not None}


@router.get("/replay")
async def replay_state(user: User = Depends(any_user), limit: int = Query(200, ge=1, le=1000)):
    """What has been replayed so far: counters and the newest transactions."""
    service = _local()
    state = await run_in_threadpool(service.status)
    events = [service.describe(e) for e in service.store.replayed(limit=limit)]
    return {**state, "events": events}


@router.post("/replay/next")
async def replay_next(user: User = Depends(any_user), count: int = Query(5, ge=1, le=50)):
    """Score the next transactions of days 152-182, one at a time, through the registered model."""
    service = _local()
    events = await run_in_threadpool(service.replay, count)
    return {"events": events, "replayed": service.store.counts(), "finished": not events}


@router.post("/replay/reset")
def replay_reset(user: User = Depends(any_user)):
    """Start the replay again from day 152; clears the queue's decisions too."""
    service = _local()
    service.store.reset()
    return {"replayed": service.store.counts()}


@router.get("/queue")
async def queue(user: User = Depends(any_user), limit: int = Query(200, ge=1, le=1000)):
    """Replayed transactions sent to review and not yet approved or declined, highest probability first."""
    service = _local()
    rows = await run_in_threadpool(service.queue, limit)
    return {"cases": rows, "replayed": service.store.counts()}


@router.get("/cases/{transaction_id}")
async def case(transaction_id: int, user: User = Depends(any_user)):
    """One replayed transaction: its score, why (SHAP), the card's earlier rows, similar past cases, decisions."""
    service = _local()
    found = await run_in_threadpool(service.case, transaction_id)
    if found is None:
        raise HTTPException(404, f"Transaction {transaction_id} has not been replayed yet")
    return found


@router.post("/cases/{transaction_id}/decision")
def decide(transaction_id: int, body: CaseDecision, user: User = Depends(any_user)):
    service = _local()
    if service.store.replayed_row(transaction_id) is None:
        raise HTTPException(404, f"Transaction {transaction_id} has not been replayed yet")
    service.store.decide(transaction_id, body.action, body.note.strip(), user.username, user.role)
    return {"decisions": service.store.decisions(transaction_id)}


@router.get("/simulator")
async def simulator(user: User = Depends(any_user)):
    """v2's calibrated probabilities on days 152-182 with labels and amounts, for the threshold simulator."""
    service = _local()
    return await run_in_threadpool(service.simulator)
