"""Messages on the transactions and decisions topics, and their validation."""

import json
import math
from datetime import datetime

from pydantic import BaseModel, Field, ValidationError, field_validator

from fraud.service.schemas import RawTransaction

MONEY_FIELDS = ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")


class InvalidMessage(Exception):
    """A message that can never be processed. It goes to the dead-letter topic."""


class TransactionEvent(BaseModel):
    """One message on the transactions topic. The key is the recipient, so one
    worker sees all of a recipient's transactions, in order."""
    event_id: str = Field(min_length=1, max_length=80)
    sent_at: datetime | None = None
    transaction: RawTransaction
    # Known only when replaying labelled data. Stored for evaluation, never used to score.
    label: int | None = Field(default=None, ge=0, le=1)

    @field_validator("transaction")
    @classmethod
    def money_is_finite(cls, txn: RawTransaction) -> RawTransaction:
        for name in MONEY_FIELDS:
            if not math.isfinite(getattr(txn, name)):
                raise ValueError(f"{name} is not a finite number")
        return txn


class DecisionEvent(BaseModel):
    """One message on the decisions topic, written by the scoring worker."""
    event_id: str = Field(min_length=1, max_length=80)
    transaction_id: int
    sent_at: datetime | None = None
    scored_at: datetime
    scoring_ms: float
    transaction: RawTransaction
    label: int | None = None
    decision: str
    summary: str
    reasons: list[dict]
    rule_hits: list[dict]
    policy_version: int
    model: dict
    model_reasons: list[str]
    features: dict


def _parse(model: type[BaseModel], value: bytes | None):
    try:
        data = json.loads(value or b"")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InvalidMessage(f"not JSON: {error}") from error
    try:
        return model.model_validate(data)
    except ValidationError as error:
        problems = [f"{'.'.join(str(p) for p in e['loc']) or 'message'}: {e['msg']}" for e in error.errors()]
        raise InvalidMessage("; ".join(problems)) from error


def parse_transaction(value: bytes | None) -> TransactionEvent:
    return _parse(TransactionEvent, value)


def parse_decision(value: bytes | None) -> DecisionEvent:
    return _parse(DecisionEvent, value)


def encode(payload: dict) -> bytes:
    return json.dumps(payload, default=str, allow_nan=False).encode()
