"""Database engine, session and tables (SQLAlchemy 2).

The schema is owned by Alembic (``alembic upgrade head``). For local
development and tests ``init_db`` creates any missing tables directly.
"""

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.types import TypeDecorator

from fraud.service.settings import get_service_settings


def now() -> datetime:
    return datetime.now(UTC)


def as_utc(value: datetime) -> datetime:
    """A datetime with its UTC zone, for values that come back without one."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class UTCDateTime(TypeDecorator):
    """A timezone-aware UTC datetime on every backend. SQLite stores
    datetimes without a zone, so the zone is put back when rows are read."""
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(16))               # "analyst" or "admin"
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)


class Transaction(Base):
    """Every transaction the service has seen. Doubles as the feature store:
    recipient-history features are computed from the rows for ``name_dest``."""
    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(primary_key=True)
    step: Mapped[int] = mapped_column(Integer)
    type: Mapped[str | None] = mapped_column(String(16))
    amount: Mapped[float] = mapped_column(Float)
    name_orig: Mapped[str | None] = mapped_column(String(64))
    name_dest: Mapped[str] = mapped_column(String(64))
    old_balance_orig: Mapped[float | None] = mapped_column(Float)
    new_balance_orig: Mapped[float | None] = mapped_column(Float)
    old_balance_dest: Mapped[float | None] = mapped_column(Float)
    new_balance_dest: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16), default="scored")   # "scored", "history", "stream" or "traffic"
    true_label: Mapped[int | None] = mapped_column(Integer)             # known only for replayed demo data
    # Set for transactions from the transactions topic, so a message handled twice is stored once.
    event_id: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)

    __table_args__ = (Index("ix_transactions_dest_step", "name_dest", "step"),
                      Index("ix_transactions_event_id", "event_id", unique=True))


class Assessment(Base):
    """One scoring result."""
    __tablename__ = "assessments"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    transaction_id: Mapped[int | None] = mapped_column(ForeignKey("transactions.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(16))
    amount: Mapped[float] = mapped_column(Float)
    raw_score: Mapped[float] = mapped_column(Float)
    fraud_probability: Mapped[float] = mapped_column(Float)
    anomaly_score: Mapped[float | None] = mapped_column(Float)
    tier: Mapped[str] = mapped_column(String(8), index=True)
    supervised_tier: Mapped[str | None] = mapped_column(String(8))
    fallback_applied: Mapped[bool] = mapped_column(Boolean, default=False)
    t_review: Mapped[float] = mapped_column(Float)
    t_block: Mapped[float] = mapped_column(Float)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    features: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, index=True)

    transaction: Mapped[Transaction | None] = relationship()


class Decision(Base):
    """What a person did with an assessment: the customer's proceed / cancel,
    or an analyst's approve / decline / escalate."""
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    assessment_id: Mapped[str] = mapped_column(ForeignKey("assessments.id"), index=True)
    actor: Mapped[str] = mapped_column(String(64))
    actor_role: Mapped[str] = mapped_column(String(16))          # "customer", "analyst" or "admin"
    action: Mapped[str] = mapped_column(String(16))
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)


class AnalystCase(Base):
    """A REVIEW-tier assessment waiting for, or resolved by, an analyst."""
    __tablename__ = "analyst_cases"
    id: Mapped[int] = mapped_column(primary_key=True)
    assessment_id: Mapped[str] = mapped_column(ForeignKey("assessments.id"), unique=True)
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)   # open / approved / declined / escalated
    amount: Mapped[float] = mapped_column(Float)
    fraud_probability: Mapped[float] = mapped_column(Float)
    opened_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, index=True)
    closed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    decided_by: Mapped[str | None] = mapped_column(String(64))

    assessment: Mapped[Assessment] = relationship()
    notes: Mapped[list["CaseNote"]] = relationship(back_populates="case", order_by="CaseNote.created_at")


class CaseNote(Base):
    __tablename__ = "case_notes"
    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("analyst_cases.id"), index=True)
    author: Mapped[str] = mapped_column(String(64))
    note: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)

    case: Mapped[AnalystCase] = relationship(back_populates="notes")


class AuditLog(Base):
    """Append-only record of every state-changing action."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, index=True)
    actor: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(48), index=True)
    entity_type: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[str] = mapped_column(String(64))
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    request_id: Mapped[str | None] = mapped_column(String(40))


class ModelVersion(Base):
    """Which registered bundle is serving, and the history of switches."""
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(16))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    activated_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    activated_by: Mapped[str | None] = mapped_column(String(64))
    meta: Mapped[dict] = mapped_column(JSON, default=dict)

    __table_args__ = (Index("ix_model_versions_name_version", "name", "version", unique=True),)


class DriftReport(Base):
    __tablename__ = "drift_reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    period: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)
    report: Mapped[dict] = mapped_column(JSON)


class FeedbackLabel(Base):
    """An outcome learned after scoring, with when it happened and when it became known."""
    __tablename__ = "feedback_labels"
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(64), index=True)
    is_fraud: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(16))              # analyst / customer / chargeback
    transaction_step: Mapped[int] = mapped_column(Integer)
    decided_step: Mapped[int] = mapped_column(Integer)
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)


class ApiClient(Base):
    """An application allowed to call the decisions API, with its own key.
    Only a hash of the key is stored; the key itself is shown once."""
    __tablename__ = "api_clients"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    key_prefix: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    key_hash: Mapped[str] = mapped_column(String(64))
    rate_limit_per_minute: Mapped[int] = mapped_column(Integer, default=600)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_by: Mapped[str] = mapped_column(String(64), default="system")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)
    revoked_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    last_used_at: Mapped[datetime | None] = mapped_column(UTCDateTime)


class PaymentDecision(Base):
    """One answer of POST /v1/decisions: APPROVE, STEP_UP or BLOCK.

    The row is written before the transaction is scored (status
    "processing"), so a second request with the same idempotency key waits
    for, or replays, the first one instead of scoring the payment twice.
    """
    __tablename__ = "payment_decisions"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("api_clients.id"), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128))
    request_hash: Mapped[str] = mapped_column(String(64))
    client_reference: Mapped[str | None] = mapped_column(String(64))
    assessment_id: Mapped[str | None] = mapped_column(ForeignKey("assessments.id"), index=True)
    # processing, decided, step_up_pending, verified, step_up_failed, step_up_abandoned,
    # approved_by_analyst or declined_by_analyst
    status: Mapped[str] = mapped_column(String(24), default="processing", index=True)
    decision: Mapped[str | None] = mapped_column(String(8), index=True)          # the first answer
    final_decision: Mapped[str | None] = mapped_column(String(8))                # APPROVE or BLOCK, once settled
    model_tier: Mapped[str | None] = mapped_column(String(8))
    model_version: Mapped[str | None] = mapped_column(String(16))
    policy_version: Mapped[int | None] = mapped_column(Integer)
    amount: Mapped[float | None] = mapped_column(Float)
    fraud_probability: Mapped[float | None] = mapped_column(Float)
    rule_hits: Mapped[list] = mapped_column(JSON, default=list)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    response: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, index=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, onupdate=now)

    assessment: Mapped[Assessment | None] = relationship()
    __table_args__ = (Index("ix_payment_decisions_client_key", "client_id", "idempotency_key", unique=True),)


class StreamDecision(Base):
    """A decision the scoring worker made on streamed traffic, stored by the
    sink worker. ``event_id`` is unique, so a message delivered twice is
    written once."""
    __tablename__ = "stream_decisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[str] = mapped_column(String(80), unique=True)
    transaction_id: Mapped[int | None] = mapped_column(ForeignKey("transactions.id"), index=True)
    assessment_id: Mapped[str | None] = mapped_column(ForeignKey("assessments.id"), index=True)
    case_id: Mapped[int | None] = mapped_column(Integer)
    decision: Mapped[str] = mapped_column(String(8), index=True)
    outcome: Mapped[str] = mapped_column(String(10))          # approved, blocked, verified or held
    model_tier: Mapped[str] = mapped_column(String(8))
    model_version: Mapped[str] = mapped_column(String(16))
    policy_version: Mapped[int | None] = mapped_column(Integer)
    type: Mapped[str | None] = mapped_column(String(16))
    amount: Mapped[float] = mapped_column(Float)
    fraud_probability: Mapped[float] = mapped_column(Float)
    rule_hits: Mapped[list] = mapped_column(JSON, default=list)
    summary: Mapped[str | None] = mapped_column(Text)
    sent_at: Mapped[datetime | None] = mapped_column(UTCDateTime)        # when the traffic generator sent it
    scored_at: Mapped[datetime] = mapped_column(UTCDateTime)
    stored_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, index=True)
    scoring_ms: Mapped[float | None] = mapped_column(Float)


class StepUpChallenge(Base):
    """A simulated one-time code sent to the customer for a STEP_UP decision."""
    __tablename__ = "step_up_challenges"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    decision_id: Mapped[str] = mapped_column(ForeignKey("payment_decisions.id"), unique=True)
    channel: Mapped[str] = mapped_column(String(16), default="sms")
    code_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)   # pending, passed, failed, abandoned
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    decision: Mapped[PaymentDecision] = relationship()


class PolicyVersion(Base):
    """One version of the decision policy (rules, lists and cost assumptions).

    A version is proposed by one admin and approved by another; exactly one
    version is active. Older active versions stay, marked superseded, so any
    of them can be brought back.
    """
    __tablename__ = "policy_versions"
    id: Mapped[int] = mapped_column(primary_key=True)                  # the version number
    status: Mapped[str] = mapped_column(String(16), index=True)        # proposed, active, superseded, rejected, withdrawn
    policy: Mapped[dict] = mapped_column(JSON)
    summary: Mapped[str] = mapped_column(Text, default="")
    based_on: Mapped[int | None] = mapped_column(Integer)
    preview: Mapped[dict | None] = mapped_column(JSON)
    proposed_by: Mapped[str] = mapped_column(String(64))
    proposed_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now)
    reviewed_by: Mapped[str | None] = mapped_column(String(64))
    reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    review_note: Mapped[str] = mapped_column(Text, default="")
    activated_at: Mapped[datetime | None] = mapped_column(UTCDateTime)


class BatchJob(Base):
    """A scored CSV file: the summary and the per-row results."""
    __tablename__ = "batch_jobs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    submitted_by: Mapped[str] = mapped_column(String(64))
    filename: Mapped[str] = mapped_column(String(128), default="")
    row_count: Mapped[int] = mapped_column(Integer)
    policy_version: Mapped[int] = mapped_column(Integer)
    model_version: Mapped[str] = mapped_column(String(16))
    summary: Mapped[dict] = mapped_column(JSON)
    result_csv: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now, index=True)


def with_driver(url: str) -> str:
    """Hosting platforms hand out PostgreSQL addresses as postgres:// or
    postgresql://; SQLAlchemy needs to be told to use the psycopg driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def make_engine(url: str | None = None):
    url = with_driver(url or get_service_settings().database_url)
    if url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool          # one shared in-memory database
        return create_engine(url, **kwargs)
    return create_engine(url, pool_pre_ping=True)


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def configure(url: str):
    """Point the module at a different database (used by tests)."""
    global engine
    engine = make_engine(url)
    SessionLocal.configure(bind=engine)
    return engine


def init_db():
    Base.metadata.create_all(engine)


def get_db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
