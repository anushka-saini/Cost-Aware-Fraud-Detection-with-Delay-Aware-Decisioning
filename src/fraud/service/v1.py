"""The decisions API (/v1): what a payments app calls before money moves,
plus the policy, batch, KPI and API-key endpoints behind the dashboard.

Client applications authenticate with an API key (X-API-Key). Dashboard
users sign in as before (Bearer token).
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service import schemas
from fraud.service.api_keys import KEY_HEADER, client_row, create_client, require_client, rotate_key
from fraud.service.core import audit, get_scorer
from fraud.service.db import ApiClient, BatchJob, PolicyVersion, User, get_db, now
from fraud.service.decision_rules import FIELDS, OPERATORS, RULE_ACTIONS
from fraud.service.decisions import (
    batch_row,
    business_kpis,
    current_view,
    get_decision,
    make_decision,
    run_batch,
    verify,
)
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
from fraud.service.security import admin_only, any_user, bearer, user_from_token

router = APIRouter(prefix="/v1")
CSV_BODY = {"requestBody": {"required": True, "content": {"text/csv": {"schema": {"type": "string"}}}}}


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

@router.post("/decisions", tags=["decisions"], status_code=201, responses={
    200: {"description": "A repeat of an earlier request with the same Idempotency-Key: the stored answer"},
    401: {"description": "Missing or invalid API key"},
    409: {"description": "The Idempotency-Key was used for a different request, or is still being processed"},
    429: {"description": "The client's rate limit is used up (see Retry-After)"}})
def create_decision(body: schemas.DecisionRequest, response: Response,
                    idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=128,
                                                  description="Unique per payment; a retry must reuse it"),
                    client: ApiClient = Depends(require_client), db: Session = Depends(get_db)):
    """Decide on a payment before it is made: APPROVE, STEP_UP (ask the
    customer for a one-time code) or BLOCK, with the reasons, the rules that
    matched, the model and policy versions and the time taken."""
    if body.client_id is not None and body.client_id != client.name:
        raise HTTPException(403, "client_id does not match the API key")
    result, replayed = make_decision(db, client, body.model_dump(), idempotency_key)
    response.headers["Idempotent-Replayed"] = "true" if replayed else "false"
    if replayed:
        response.status_code = 200
    return result


@router.get("/decisions/{decision_id}", tags=["decisions"])
def read_decision(decision_id: str, client: ApiClient = Depends(require_client), db: Session = Depends(get_db)):
    """A decision and where the payment stands now (for example after a step-up)."""
    return current_view(db, get_decision(db, client, decision_id))


@router.post("/decisions/{decision_id}/verify", tags=["decisions"])
def verify_step_up(decision_id: str, body: schemas.VerifyRequest, client: ApiClient = Depends(require_client),
                   db: Session = Depends(get_db)):
    """The result of a step-up check: the code the customer typed, or
    ``abandoned: true``. Three wrong codes, giving up or letting the code
    expire hold the payment and open an analyst case."""
    if not body.abandoned and body.code is None:
        raise HTTPException(422, "Send the six-digit code, or abandoned: true")
    return verify(db, client, decision_id, body.code, body.abandoned)


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def batch_caller(response: Response, key: str | None = Depends(KEY_HEADER),
                 credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> str:
    """Batch files come from client applications (API key) or from the dashboard (signed in)."""
    if key:
        return f"client:{require_client(response, key, db).name}"
    if credentials is not None:
        return user_from_token(credentials.credentials, db).username
    raise HTTPException(401, "Send an API key (X-API-Key) or sign in")


@router.post("/batch", tags=["batch"], openapi_extra=CSV_BODY, status_code=201)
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


@router.get("/batch", tags=["batch"])
def list_batches(db: Session = Depends(get_db), user: User = Depends(any_user)):
    jobs = db.scalars(select(BatchJob).order_by(BatchJob.created_at.desc()).limit(50)).all()
    return {"batches": [batch_row(j) for j in jobs]}


@router.get("/batch/{batch_id}", tags=["batch"])
def read_batch(batch_id: str, caller: str = Depends(batch_caller), db: Session = Depends(get_db)):
    job = db.get(BatchJob, batch_id)
    if job is None:
        raise HTTPException(404, "Batch not found")
    return batch_row(job)


@router.get("/batch/{batch_id}/results.csv", tags=["batch"], response_class=PlainTextResponse)
def batch_results(batch_id: str, caller: str = Depends(batch_caller), db: Session = Depends(get_db)):
    job = db.get(BatchJob, batch_id)
    if job is None:
        raise HTTPException(404, "Batch not found")
    return PlainTextResponse(job.result_csv, media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={job.id}.csv"})


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------

@router.get("/kpis", tags=["kpis"])
def kpis(db: Session = Depends(get_db), user: User = Depends(any_user)):
    """Fraud loss prevented, money at risk in the queue, step-up rate,
    false-block rate, analyst workload and p95 decision time."""
    return business_kpis(db)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

@router.get("/policy", tags=["policy"])
def read_policy(db: Session = Depends(get_db), user: User = Depends(any_user)):
    scorer = get_scorer()
    pending = db.scalars(select(PolicyVersion).where(PolicyVersion.status == "proposed").order_by(PolicyVersion.id)).all()
    return {
        "active": version_row(db.get(PolicyVersion, active_version(db).id)),
        "pending": [version_row(v) for v in pending],
        "thresholds": {"step_up": scorer.t_review, "block": scorer.t_block, "model": f"{scorer.name} {scorer.version}",
                       "editable": False,
                       "note": "The thresholds belong to the registered model and change only with a new model release."},
        "fields": FIELDS, "operators": list(OPERATORS), "actions": list(RULE_ACTIONS),
    }


@router.get("/policy/versions", tags=["policy"])
def policy_versions(db: Session = Depends(get_db), user: User = Depends(any_user)):
    return {"versions": [version_row(v) for v in db.scalars(select(PolicyVersion).order_by(PolicyVersion.id.desc()))]}


@router.get("/policy/active.yaml", tags=["policy"], response_class=PlainTextResponse)
def active_policy_yaml(db: Session = Depends(get_db), user: User = Depends(any_user)):
    """The policy in force, in the same format as configs/service/decision_policy.yaml."""
    return PlainTextResponse(policy_yaml(db.get(PolicyVersion, active_version(db).id)), media_type="text/yaml")


@router.post("/policy/preview", tags=["policy"])
def preview_policy(body: schemas.PolicyPreviewRequest, db: Session = Depends(get_db), user: User = Depends(any_user)):
    """What a policy would decide on the replayed held-out transactions, next to the active one."""
    result = preview(checked_policy(body.policy), active_version(db).policy)
    if result is None:
        raise HTTPException(404, "No replay data to preview on. Run scripts/build_demo_data.py")
    return result


@router.post("/policy/proposals", tags=["policy"], status_code=201)
def propose_policy(body: schemas.PolicyProposal, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Propose a new policy version. It goes live only when a different admin approves it."""
    return version_row(propose(db, user, body.policy, body.summary))


@router.post("/policy/proposals/{version_id}/approve", tags=["policy"])
def approve_policy(version_id: int, body: schemas.PolicyReview, db: Session = Depends(get_db),
                   user: User = Depends(admin_only)):
    return version_row(approve(db, version_id, user, body.note))


@router.post("/policy/proposals/{version_id}/reject", tags=["policy"])
def reject_policy(version_id: int, body: schemas.PolicyReview, db: Session = Depends(get_db),
                  user: User = Depends(admin_only)):
    return version_row(reject(db, version_id, user, body.note))


@router.post("/policy/rollback", tags=["policy"])
def rollback_policy(body: schemas.PolicyRollback, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Bring back an earlier approved version, at once."""
    return version_row(rollback(db, body.version, user, body.reason))


# ---------------------------------------------------------------------------
# API clients
# ---------------------------------------------------------------------------

def _client(db: Session, client_id: int) -> ApiClient:
    client = db.get(ApiClient, client_id)
    if client is None:
        raise HTTPException(404, "Client not found")
    return client


@router.get("/clients", tags=["clients"])
def list_clients(db: Session = Depends(get_db), user: User = Depends(admin_only)):
    return {"clients": [client_row(c) for c in db.scalars(select(ApiClient).order_by(ApiClient.id))]}


@router.post("/clients", tags=["clients"], status_code=201)
def add_client(body: schemas.ApiClientIn, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Register a client application. The key is in this response only: it is not stored."""
    refuse_in_demo("Creating API keys")
    if db.scalar(select(ApiClient).where(ApiClient.name == body.name)) is not None:
        raise HTTPException(409, f"A client named {body.name!r} already exists")
    client, key = create_client(db, body.name, user.username, body.rate_limit_per_minute)
    audit(db, user.username, user.role, "client.create", "api_client", client.id, {"name": client.name})
    db.commit()
    return {**client_row(client), "api_key": key}


@router.post("/clients/{client_id}/rotate", tags=["clients"])
def rotate_client_key(client_id: int, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Issue a new key; the old one stops working at once."""
    refuse_in_demo("Rotating API keys")
    client = _client(db, client_id)
    key = rotate_key(db, client)
    audit(db, user.username, user.role, "client.rotate_key", "api_client", client.id, {"name": client.name})
    db.commit()
    return {**client_row(client), "api_key": key}


@router.post("/clients/{client_id}/revoke", tags=["clients"])
def revoke_client(client_id: int, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    refuse_in_demo("Revoking API keys")
    client = _client(db, client_id)
    if not client.is_active:
        raise HTTPException(409, "This client is already revoked")
    client.is_active, client.revoked_at = False, now()
    audit(db, user.username, user.role, "client.revoke", "api_client", client.id, {"name": client.name})
    db.commit()
    return client_row(client)
