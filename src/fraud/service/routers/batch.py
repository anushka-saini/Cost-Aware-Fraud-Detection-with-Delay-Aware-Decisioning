"""Batch scoring of CSV files: /ops/batch.

Files come from the dashboard (signed in) or from a client application (API key).
"""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service.api_keys import KEY_HEADER, require_client
from fraud.service.db import BatchJob, User, get_db
from fraud.service.decisions import batch_row, run_batch
from fraud.service.security import any_user, bearer, user_from_token

router = APIRouter(prefix="/ops/batch", tags=["batch"])
CSV_BODY = {"requestBody": {"required": True, "content": {"text/csv": {"schema": {"type": "string"}}}}}


def batch_caller(response: Response, key: str | None = Depends(KEY_HEADER),
                 credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                 db: Session = Depends(get_db)) -> str:
    """Who sent the file: ``client:<name>`` for an API key, else the signed-in user."""
    if key:
        return f"client:{require_client(response, key, db).name}"
    if credentials is not None:
        return user_from_token(credentials.credentials, db).username
    raise HTTPException(401, "Send an API key (X-API-Key) or sign in")


def _get_job(db: Session, batch_id: str) -> BatchJob:
    job = db.get(BatchJob, batch_id)
    if job is None:
        raise HTTPException(404, "Batch not found")
    return job


@router.post("", openapi_extra=CSV_BODY, status_code=201)
async def submit_batch(request: Request, filename: str = Query(default="upload.csv", max_length=128),
                       caller: str = Depends(batch_caller), db: Session = Depends(get_db)):
    """Score a CSV of transactions (the PaySim columns; an isFraud or
    actual_fraud column is optional). Nothing is stored except the result:
    the rows do not become recipient history and open no cases."""
    try:
        text = (await request.body()).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "The file must be UTF-8 text") from exc
    job = await run_in_threadpool(run_batch, db, text, filename, caller)
    return batch_row(job)


@router.get("")
def list_batches(db: Session = Depends(get_db), user: User = Depends(any_user)):
    jobs = db.scalars(select(BatchJob).order_by(BatchJob.created_at.desc()).limit(50)).all()
    return {"batches": [batch_row(j) for j in jobs]}


@router.get("/{batch_id}")
def read_batch(batch_id: str, caller: str = Depends(batch_caller), db: Session = Depends(get_db)):
    return batch_row(_get_job(db, batch_id))


@router.get("/{batch_id}/results.csv", response_class=PlainTextResponse)
def batch_results(batch_id: str, caller: str = Depends(batch_caller), db: Session = Depends(get_db)):
    job = _get_job(db, batch_id)
    return PlainTextResponse(job.result_csv, media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={job.id}.csv"})
