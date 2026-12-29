"""Dashboard sign-in: /ops/auth."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraud.service import schemas
from fraud.service.core import audit
from fraud.service.db import User, get_db
from fraud.service.security import any_user, create_token, verify_password

router = APIRouter(prefix="/ops/auth", tags=["auth"])


@router.post("/login")
def login(body: schemas.LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == body.username))
    if user is None or not verify_password(body.password, user.password_hash):
        audit(db, body.username, "unknown", "auth.login_failed", "user", body.username)
        db.commit()
        raise HTTPException(401, "Incorrect username or password")
    audit(db, user.username, user.role, "auth.login", "user", user.username)
    db.commit()
    token = create_token(user.username, user.role)
    return {"access_token": token, "token_type": "bearer", "username": user.username, "role": user.role}


@router.get("/me")
def me(user: User = Depends(any_user)):
    return {"username": user.username, "role": user.role}
