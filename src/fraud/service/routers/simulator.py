"""The threshold simulator: /ops/simulator and /ops/thresholds."""

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from fraud.service import schemas
from fraud.service.core import audit, get_scorer
from fraud.service.db import User, get_db
from fraud.service.security import admin_only, any_user
from fraud.service.settings import get_service_settings

router = APIRouter(prefix="/ops", tags=["simulator"])


@router.get("/simulator/scores")
def simulator_scores(split: str = Query(default="eval_2", pattern="^(eval_2|held_out)$"),
                     user: User = Depends(any_user)):
    """Precomputed scores for the threshold simulator: every fraud case
    exactly, and legitimate transactions as a fine histogram of scores."""
    path = Path(get_service_settings().simulator_dir) / f"{split}.json"
    if not path.is_file():
        raise HTTPException(404, f"No simulator data for {split}. Run scripts/build_simulator_data.py")
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/thresholds/proposals")
def propose_thresholds(body: schemas.ThresholdProposal, db: Session = Depends(get_db),
                       user: User = Depends(admin_only)):
    """Record a proposed threshold change. This never changes the serving
    thresholds: a proposal is an audit-log entry for a later reviewed release.
    That is also why it stays open in the public demo."""
    if body.t_review > body.t_block:
        raise HTTPException(422, "t_review must not exceed t_block")
    scorer = get_scorer()
    current = {"t_review": scorer.t_review, "t_block": scorer.t_block}
    audit(db, user.username, user.role, "thresholds.propose", "model_version", scorer.version,
          {**body.model_dump(), "current": current})
    db.commit()
    return {"status": "proposal_recorded", "applied": False}
