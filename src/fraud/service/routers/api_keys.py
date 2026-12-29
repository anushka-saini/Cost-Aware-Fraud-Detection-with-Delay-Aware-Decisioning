"""API keys for payment apps, managed by admins: /ops/api-keys."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service import schemas
from fraud.service.api_keys import client_row, create_client, rotate_key
from fraud.service.core import audit
from fraud.service.db import ApiClient, User, get_db, now
from fraud.service.demo import refuse_in_demo
from fraud.service.security import admin_only

router = APIRouter(prefix="/ops/api-keys", tags=["api keys"])


def _get_client(db: Session, client_id: int) -> ApiClient:
    client = db.get(ApiClient, client_id)
    if client is None:
        raise HTTPException(404, "Client not found")
    return client


@router.get("")
def list_clients(db: Session = Depends(get_db), user: User = Depends(admin_only)):
    return {"clients": [client_row(c) for c in db.scalars(select(ApiClient).order_by(ApiClient.id))]}


@router.post("", status_code=201)
def add_client(body: schemas.ApiClientIn, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Register a client application. The key is in this response only: it is not stored."""
    refuse_in_demo("Creating API keys")
    if db.scalar(select(ApiClient).where(ApiClient.name == body.name)) is not None:
        raise HTTPException(409, f"A client named {body.name!r} already exists")
    client, key = create_client(db, body.name, user.username, body.rate_limit_per_minute)
    audit(db, user.username, user.role, "client.create", "api_client", client.id, {"name": client.name})
    db.commit()
    return {**client_row(client), "api_key": key}


@router.post("/{client_id}/rotate")
def rotate_client_key(client_id: int, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    """Issue a new key; the old one stops working at once."""
    refuse_in_demo("Rotating API keys")
    client = _get_client(db, client_id)
    key = rotate_key(db, client)
    audit(db, user.username, user.role, "client.rotate_key", "api_client", client.id, {"name": client.name})
    db.commit()
    return {**client_row(client), "api_key": key}


@router.post("/{client_id}/revoke")
def revoke_client(client_id: int, db: Session = Depends(get_db), user: User = Depends(admin_only)):
    refuse_in_demo("Revoking API keys")
    client = _get_client(db, client_id)
    if not client.is_active:
        raise HTTPException(409, "This client is already revoked")
    client.is_active = False
    client.revoked_at = now()
    audit(db, user.username, user.role, "client.revoke", "api_client", client.id, {"name": client.name})
    db.commit()
    return client_row(client)
