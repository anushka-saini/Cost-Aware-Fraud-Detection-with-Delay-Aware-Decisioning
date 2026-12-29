"""The decisions API for payment apps: /v1.

What a payments app calls before money moves. Every endpoint here needs the
app's API key (X-API-Key); the dashboard's endpoints are under /ops.
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from sqlalchemy.orm import Session

from fraud.service import schemas
from fraud.service.api_keys import require_client
from fraud.service.db import ApiClient, get_db
from fraud.service.decisions import current_view, get_decision, make_decision, verify

router = APIRouter(prefix="/v1/decisions", tags=["decisions"])

CREATE_RESPONSES = {
    200: {"description": "A repeat of an earlier request with the same Idempotency-Key: the stored answer"},
    401: {"description": "Missing or invalid API key"},
    409: {"description": "The Idempotency-Key was used for a different request, or is still being processed"},
    429: {"description": "The client's rate limit is used up (see Retry-After)"},
}


@router.post("", status_code=201, responses=CREATE_RESPONSES)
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


@router.get("/{decision_id}")
def read_decision(decision_id: str, client: ApiClient = Depends(require_client), db: Session = Depends(get_db)):
    """A decision and where the payment stands now (for example after a step-up)."""
    return current_view(db, get_decision(db, client, decision_id))


@router.post("/{decision_id}/verify")
def verify_step_up(decision_id: str, body: schemas.VerifyRequest, client: ApiClient = Depends(require_client),
                   db: Session = Depends(get_db)):
    """The result of a step-up check: the code the customer typed, or
    ``abandoned: true``. Three wrong codes, giving up or letting the code
    expire hold the payment and open an analyst case."""
    if not body.abandoned and body.code is None:
        raise HTTPException(422, "Send the six-digit code, or abandoned: true")
    return verify(db, client, decision_id, body.code, body.abandoned)
