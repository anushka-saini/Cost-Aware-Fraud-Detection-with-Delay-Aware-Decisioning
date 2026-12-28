"""API keys for client applications, and a per-client rate limit.

A key looks like ``fdk_<prefix>_<secret>``. The prefix finds the client; only
a SHA-256 hash of the whole key is stored, and it is compared in constant
time. Keys are long random strings, so a plain hash is enough (passwords,
which are short and guessable, use PBKDF2 instead).
"""

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import timedelta

from fastapi import Depends, HTTPException, Response, status
from fastapi.security import APIKeyHeader
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service.db import ApiClient, get_db, now
from fraud.service.settings import get_service_settings

KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False, description="The client application's API key")
DEMO_CLIENT_NAME = "demo-payments-app"
LAST_USED_EVERY = timedelta(minutes=1)      # how often last_used_at is written


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def split_key(key: str) -> tuple[str, str] | None:
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] != "fdk" or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


def new_key() -> tuple[str, str]:
    """A fresh (prefix, key) pair."""
    prefix = secrets.token_hex(4)
    return prefix, f"fdk_{prefix}_{secrets.token_urlsafe(24)}"


def create_client(db: Session, name: str, created_by: str, rate_limit_per_minute: int | None = None,
                  key: str | None = None) -> tuple[ApiClient, str]:
    """Register a client. Returns it with its key, which is not stored and cannot be shown again."""
    if key is None:
        prefix, key = new_key()
    else:
        parts = split_key(key)
        if parts is None:
            raise ValueError("an API key must look like fdk_<prefix>_<secret>")
        prefix = parts[0]
    limit = rate_limit_per_minute or get_service_settings().client_rate_limit_per_minute
    client = ApiClient(name=name, key_prefix=prefix, key_hash=hash_key(key), rate_limit_per_minute=limit,
                       created_by=created_by)
    db.add(client)
    db.flush()
    return client, key


def rotate_key(db: Session, client: ApiClient) -> str:
    prefix, key = new_key()
    client.key_prefix, client.key_hash = prefix, hash_key(key)
    return key


def ensure_demo_client(db: Session) -> bool:
    """Register the demo payments app with FRAUD_DEMO_API_KEY, in development
    and in the public demo only. Never in a real production deployment."""
    settings = get_service_settings()
    if settings.environment == "production" and not settings.demo_mode:
        return False
    if db.scalar(select(ApiClient).where(ApiClient.name == DEMO_CLIENT_NAME)) is not None:
        return False
    create_client(db, DEMO_CLIENT_NAME, "system", key=settings.demo_api_key)
    db.commit()
    return True


class ClientRateLimiter:
    """Sliding one-minute window per client, in this worker's memory (see
    RateLimitMiddleware for what that means with several workers)."""

    def __init__(self):
        self.hits: dict[int, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, client_id: int, limit: int) -> tuple[bool, int, int]:
        """Record one request. Returns (allowed, remaining, seconds until a slot frees up)."""
        with self.lock:
            window, current = self.hits[client_id], time.monotonic()
            while window and current - window[0] > 60:
                window.popleft()
            if len(window) >= limit:
                return False, 0, max(1, int(60 - (current - window[0])))
            window.append(current)
            return True, limit - len(window), 0

    def reset(self):
        with self.lock:
            self.hits.clear()


limiter = ClientRateLimiter()


def require_client(response: Response, key: str | None = Depends(KEY_HEADER), db: Session = Depends(get_db)) -> ApiClient:
    """Dependency: the request carries a valid, active API key and is within its client's rate limit."""
    if not key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing API key (X-API-Key header)")
    parts = split_key(key)
    client = db.scalar(select(ApiClient).where(ApiClient.key_prefix == parts[0])) if parts else None
    if client is None or not hmac.compare_digest(client.key_hash, hash_key(key)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key")
    if not client.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This API key has been revoked")
    if client.rate_limit_per_minute > 0:
        allowed, remaining, wait = limiter.check(client.id, client.rate_limit_per_minute)
        if not allowed:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded for this API key",
                                headers={"Retry-After": str(wait), "X-RateLimit-Limit": str(client.rate_limit_per_minute),
                                         "X-RateLimit-Remaining": "0"})
        response.headers["X-RateLimit-Limit"] = str(client.rate_limit_per_minute)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
    stamp = now()
    if client.last_used_at is None or stamp - client.last_used_at > LAST_USED_EVERY:
        client.last_used_at = stamp
        db.commit()
    return client


def client_row(c: ApiClient) -> dict:
    return {"id": c.id, "name": c.name, "key_prefix": f"fdk_{c.key_prefix}_", "rate_limit_per_minute": c.rate_limit_per_minute,
            "is_active": c.is_active, "created_by": c.created_by, "created_at": c.created_at.isoformat(),
            "revoked_at": c.revoked_at.isoformat() if c.revoked_at else None,
            "last_used_at": c.last_used_at.isoformat() if c.last_used_at else None}
