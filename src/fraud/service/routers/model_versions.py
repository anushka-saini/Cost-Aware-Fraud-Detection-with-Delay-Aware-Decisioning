"""The serving model and the registry: /ops/models."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.features import TRANSACTION_TYPES
from fraud.registry import list_versions
from fraud.service import schemas
from fraud.service.core import audit, get_scorer, state, sync_model_versions
from fraud.service.db import ModelVersion, User, get_db
from fraud.service.demo import refuse_in_demo
from fraud.service.security import admin_only, any_user
from fraud.service.settings import get_service_settings

router = APIRouter(prefix="/ops/models", tags=["models"])

# Hyperparameters worth showing, whichever model family is serving.
SHOWN_PARAMS = ["n_estimators", "max_depth", "min_samples_leaf", "class_weight", "num_leaves", "min_child_samples",
                "scale_pos_weight"]


@router.get("/active")
def active_model():
    """The model this worker is serving: features, thresholds, settings and where it came from."""
    scorer = get_scorer()
    first = scorer.models[0]
    params = first.get_params() if hasattr(first, "get_params") else {}
    bundle = scorer.bundle
    return {
        **scorer.info(),
        "params": {k: params[k] for k in SHOWN_PARAMS if k in params},
        "metrics": bundle.get("metrics"),
        "train_days": bundle.get("train_days"),
        "protocol": bundle.get("protocol"),
        "git_hash": bundle.get("git_hash"),
        "created_at": bundle.get("created_at"),
        "transaction_types": TRANSACTION_TYPES,
    }


def _version_row(m: ModelVersion) -> dict:
    return {"name": m.name, "version": m.version, "is_active": m.is_active,
            "activated_at": m.activated_at.isoformat() if m.activated_at else None,
            "activated_by": m.activated_by, **m.meta}


@router.get("")
def models(db: Session = Depends(get_db), user: User = Depends(any_user)):
    sync_model_versions(db)
    rows = db.scalars(select(ModelVersion).where(ModelVersion.name == get_service_settings().model_name)).all()
    rows = sorted(rows, key=lambda m: int(m.version.lstrip("v")))
    return {"active": get_scorer().version, "versions": [_version_row(m) for m in rows]}


@router.post("/rollback")
def rollback(body: schemas.RollbackRequest, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Switch the serving model to another registered version (default: the one before the active one)."""
    refuse_in_demo("Switching the model")
    versions = list_versions(get_service_settings().model_name)
    current = get_scorer().version
    target = body.version
    if target is None:
        position = versions.index(current)
        if position == 0:
            raise HTTPException(409, "There is no earlier version to roll back to")
        target = versions[position - 1]
    if target not in versions:
        raise HTTPException(404, f"Unknown version {target!r}; available: {versions}")
    if target == current:
        raise HTTPException(409, f"Version {target} is already active")
    state.load(target)
    sync_model_versions(db, activated_by=user.username)
    audit(db, user.username, user.role, "model.activate", "model_version", target,
          {"from": current, "to": target, "reason": body.reason})
    db.commit()
    return {"status": "activated", "from": current, "active": target}
