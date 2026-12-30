"""The decision policy (business rules), with two-admin approval: /ops/policy."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service import schemas
from fraud.service.core import get_scorer
from fraud.service.db import PolicyVersion, User, get_db
from fraud.service.decision_rules import FIELDS, OPERATORS, RULE_ACTIONS
from fraud.service.demo import refuse_in_demo
from fraud.service.policy import (
    active_version,
    approve,
    checked_policy,
    policy_yaml,
    preview,
    propose,
    reject,
    rollback,
    version_row,
)
from fraud.service.security import admin_only, any_user

router = APIRouter(prefix="/ops/policy", tags=["policy"])


def _thresholds() -> dict:
    scorer = get_scorer()
    return {"step_up": scorer.t_review, "block": scorer.t_block, "model": f"{scorer.name} {scorer.version}",
            "editable": False,
            "note": "The thresholds belong to the registered model and change only with a new model release."}


@router.get("")
def read_policy(db: Session = Depends(get_db), user: User = Depends(any_user)):
    proposed = select(PolicyVersion).where(PolicyVersion.status == "proposed").order_by(PolicyVersion.id)
    return {
        "active": version_row(db.get(PolicyVersion, active_version(db).id)),
        "pending": [version_row(v) for v in db.scalars(proposed)],
        "thresholds": _thresholds(),
        "fields": FIELDS,
        "operators": list(OPERATORS),
        "actions": list(RULE_ACTIONS),
    }


@router.get("/versions")
def policy_versions(db: Session = Depends(get_db), user: User = Depends(any_user)):
    newest_first = select(PolicyVersion).order_by(PolicyVersion.id.desc())
    return {"versions": [version_row(v) for v in db.scalars(newest_first)]}


@router.get("/active.yaml", response_class=PlainTextResponse)
def active_policy_yaml(db: Session = Depends(get_db), user: User = Depends(any_user)):
    """The policy in force, in the same format as configs/service/decision_policy.yaml."""
    active = db.get(PolicyVersion, active_version(db).id)
    return PlainTextResponse(policy_yaml(active), media_type="text/yaml")


@router.post("/preview")
def preview_policy(body: schemas.PolicyPreviewRequest, db: Session = Depends(get_db), user: User = Depends(any_user)):
    """What a policy would decide on the replayed held-out transactions, next to the active one."""
    result = preview(checked_policy(body.policy), active_version(db).policy)
    if result is None:
        raise HTTPException(404, "No replay data to preview on. Run scripts/build_demo_data.py")
    return result


@router.post("/proposals", status_code=201)
def propose_policy(body: schemas.PolicyProposal, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Propose a new policy version. It goes live only when a different admin approves it."""
    return version_row(propose(db, user, body.policy, body.summary))


@router.post("/proposals/{version_id}/approve")
def approve_policy(version_id: int, body: schemas.PolicyReview, db: Session = Depends(get_db),
                   user: User = Depends(admin_only)):
    refuse_in_demo("Putting a policy change in force")
    return version_row(approve(db, version_id, user, body.note))


@router.post("/proposals/{version_id}/reject")
def reject_policy(version_id: int, body: schemas.PolicyReview, db: Session = Depends(get_db),
                  user: User = Depends(admin_only)):
    return version_row(reject(db, version_id, user, body.note))


@router.post("/rollback")
def rollback_policy(body: schemas.PolicyRollback, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Bring back an earlier approved version, at once."""
    refuse_in_demo("Restoring an earlier policy")
    return version_row(rollback(db, body.version, user, body.reason))
