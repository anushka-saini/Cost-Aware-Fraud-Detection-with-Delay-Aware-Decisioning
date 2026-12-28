"""Shared service state and the operations several routers need:
the active scorer, the SQL feature store, scoring-and-recording, and the audit log."""

import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd
from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fraud.features import compute_online_features, hour_sin_cos, to_model_frame
from fraud.registry import list_versions, load_bundle
from fraud.service.db import AnalystCase, Assessment, AuditLog, ModelVersion, Transaction, get_db, now
from fraud.service.settings import get_service_settings
from fraud.serving import Scorer

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


# ---------------------------------------------------------------------------
# Active model
# ---------------------------------------------------------------------------

class ModelState:
    """The scorer currently serving. Swapped atomically on activate / rollback."""

    def __init__(self):
        self.scorer: Scorer | None = None
        self.checked_at = 0.0       # when this worker last compared its version with the database

    def load(self, version: str | None = None) -> Scorer:
        settings = get_service_settings()
        scorer = Scorer(load_bundle(settings.model_name, version))
        if settings.max_label_age_days is not None:
            scorer.staleness["max_label_age_days"] = settings.max_label_age_days
        self.scorer = scorer
        return scorer


state = ModelState()


def get_scorer() -> Scorer:
    if state.scorer is None:
        state.load(get_service_settings().model_version)
    return state.scorer


def warm_up(scorer: Scorer):
    """Explain one made-up payment, so SHAP is imported and the explainers
    are built at startup rather than during the first flagged payment
    (which then took about ten seconds)."""
    features = compute_online_features(history_steps=[], history_amounts=[], step=1, type="PAYMENT", amount=1.0,
                                       old_balance_origin=1.0, new_balance_origin=0.0, old_balance_destination=0.0,
                                       new_balance_destination=1.0)
    scorer.top_reasons(to_model_frame([features], scorer.base_columns))


ACTIVE_VERSION_CHECK_SECONDS = 10


def active_version_in_db(db: Session) -> str | None:
    return db.scalar(select(ModelVersion.version).where(
        ModelVersion.name == get_service_settings().model_name, ModelVersion.is_active.is_(True)))


def follow_active_version(db: Session = Depends(get_db)):
    """Keep this worker on the version the database marks as active.

    Each worker process holds its own copy of the model. When an admin rolls
    back, only the worker that handled that request switches at once; the
    database records the new active version, and every other worker notices
    here (checking at most every 10 seconds) and loads it too.
    """
    if time.monotonic() - state.checked_at < ACTIVE_VERSION_CHECK_SECONDS:
        return
    state.checked_at = time.monotonic()
    active = active_version_in_db(db)
    if active and active != get_scorer().version and active in list_versions(get_service_settings().model_name):
        state.load(active)


def sync_model_versions(db: Session, activated_by: str = "system"):
    """Mirror the on-disk registry into the model_versions table and make sure
    exactly one version is marked active (the one that is loaded)."""
    settings = get_service_settings()
    scorer = get_scorer()
    known = {m.version: m for m in db.scalars(select(ModelVersion).where(ModelVersion.name == settings.model_name))}
    for version in list_versions(settings.model_name):
        if version not in known:
            bundle = load_bundle(settings.model_name, version)
            meta = {k: bundle.get(k) for k in ("metrics", "thresholds", "train_days", "protocol", "git_hash",
                                               "created_at", "calibration", "staleness", "feature_columns")}
            known[version] = ModelVersion(name=settings.model_name, version=version, meta=meta)
            db.add(known[version])
    active = [m for m in known.values() if m.is_active]
    if len(active) != 1 or active[0].version != scorer.version:
        for m in known.values():
            m.is_active = m.version == scorer.version
            if m.is_active:
                m.activated_at, m.activated_by = now(), activated_by
    db.commit()


# ---------------------------------------------------------------------------
# Feature store
# ---------------------------------------------------------------------------

class SqlHistoryStore:
    """Recipient history from the transactions table (index on name_dest, step)."""

    def __init__(self, db: Session):
        self.db = db

    def get(self, destination: str, before_id: int | None = None):
        query = select(Transaction.step, Transaction.amount).where(Transaction.name_dest == destination)
        if before_id is not None:
            query = query.where(Transaction.id < before_id)
        rows = self.db.execute(query.order_by(Transaction.id)).all()
        return [r[0] for r in rows], [r[1] for r in rows]

    def recent(self, destination: str, limit: int = 20, before_id: int | None = None) -> list[Transaction]:
        query = select(Transaction).where(Transaction.name_dest == destination)
        if before_id is not None:
            query = query.where(Transaction.id < before_id)
        return list(self.db.scalars(query.order_by(Transaction.id.desc()).limit(limit)))


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def audit(db: Session, actor: str, role: str, action: str, entity_type: str, entity_id, detail: dict | None = None):
    db.add(AuditLog(actor=actor, role=role, action=action, entity_type=entity_type, entity_id=str(entity_id),
                    detail=detail or {}, request_id=request_id_var.get()))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _reasons(scorer: Scorer, row: pd.DataFrame, scored) -> list[str]:
    """Plain-English reasons for a flagged transaction.

    Callers work these out before writing anything to the database. The first
    explanation after a start imports SHAP, which takes several seconds; doing
    it while holding SQLite's write lock made other requests fail with
    "database is locked" (found by scripts/benchmark_api.py).
    """
    return scorer.top_reasons(row) if scored["tier"] != "ALLOW" else []


@dataclass
class Evaluation:
    """The model's view of one raw transaction: its features, scores and reasons."""
    features: dict
    row: pd.DataFrame
    scored: pd.Series
    reasons: list[str]


def evaluate(scorer: Scorer, txns: list[dict], histories: list[tuple[list, list]]) -> list[Evaluation]:
    """Score raw transactions whose recipient histories (steps, amounts) are known.

    The API scores one transaction and the scoring worker a batch; both come
    through here. Rows are scored together per day, which gives exactly the
    same numbers as scoring each row alone and is about a hundred times faster.
    """
    features = [compute_online_features(
        history_steps=steps, history_amounts=amounts, step=txn["step"], type=txn["type"], amount=txn["amount"],
        old_balance_origin=txn["oldbalanceOrg"], new_balance_origin=txn["newbalanceOrig"],
        old_balance_destination=txn["oldbalanceDest"], new_balance_destination=txn["newbalanceDest"],
    ) for txn, (steps, amounts) in zip(txns, histories, strict=True)]
    frame = to_model_frame(features, scorer.base_columns)
    days = pd.Series([int(txn["step"]) // 24 for txn in txns], index=frame.index)
    scored = pd.concat([scorer.score_frame(frame.loc[days == day], current_day=int(day)) for day in days.unique()])
    scored = scored.loc[frame.index]
    results = []
    for i in range(len(txns)):
        row, result = frame.iloc[[i]], scored.iloc[i]
        results.append(Evaluation(features[i], row, result, _reasons(scorer, row, result)))
    return results


FALLBACK_REASON = ("this transaction looking unlike ordinary traffic (the fraud model's labels are out of date, "
                   "so the anomaly detector is being relied on)")


def stored_reasons(scored, reasons: list[str]) -> list[str]:
    return [FALLBACK_REASON] if scored["fallback_applied"] else reasons


def stored_features(features: dict) -> dict:
    """Feature values as plain Python numbers, as they are stored and returned."""
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in features.items()}


def _record(db: Session, scorer: Scorer, row: pd.DataFrame, scored, *, amount: float, features: dict,
            transaction: Transaction | None, actor: str, reasons: list[str], open_case: bool = True) -> Assessment:
    tier = scored["tier"]
    reasons = stored_reasons(scored, reasons)
    assessment = Assessment(
        id=f"a-{uuid.uuid4().hex[:20]}", transaction_id=transaction.id if transaction else None,
        model_name=scorer.name, model_version=scorer.version, amount=float(amount),
        raw_score=float(scored["raw_score"]), fraud_probability=float(scored["fraud_probability"]),
        anomaly_score=float(scored["anomaly_score"]) if "anomaly_score" in scored else None,
        tier=tier, supervised_tier=scored["supervised_tier"], fallback_applied=bool(scored["fallback_applied"]),
        t_review=scorer.t_review, t_block=scorer.t_block, reasons=reasons,
        features=stored_features(features),
    )
    assessment.model_stale = bool(scored["model_stale"])      # not stored: derivable from the model version
    db.add(assessment)
    if tier == "REVIEW" and open_case:
        db.flush()
        db.add(AnalystCase(assessment_id=assessment.id, amount=float(amount),
                           fraud_probability=assessment.fraud_probability))
    if tier != "ALLOW":
        audit(db, actor, "system", f"assessment.{tier.lower()}", "assessment", assessment.id,
              {"fraud_probability": assessment.fraud_probability, "amount": float(amount),
               "model_version": scorer.version, "fallback_applied": assessment.fallback_applied})
    db.commit()
    return assessment


def score_raw(db: Session, txn: dict, *, source: str = "scored", true_label: int | None = None,
              actor: str = "scoring-api", open_case: bool = True) -> Assessment:
    """Score a raw transaction: look up the recipient's history, compute the
    features, score, then store the transaction so it becomes history.

    A REVIEW-tier result opens an analyst case unless ``open_case`` is False
    (the decisions API asks the customer for a one-time code first)."""
    scorer = get_scorer()
    [result] = evaluate(scorer, [txn], [SqlHistoryStore(db).get(txn["nameDest"])])      # before any database write
    transaction = Transaction(
        step=txn["step"], type=txn["type"], amount=txn["amount"], name_orig=txn.get("nameOrig"),
        name_dest=txn["nameDest"], old_balance_orig=txn["oldbalanceOrg"], new_balance_orig=txn["newbalanceOrig"],
        old_balance_dest=txn["oldbalanceDest"], new_balance_dest=txn["newbalanceDest"],
        source=source, true_label=true_label,
    )
    db.add(transaction)
    db.flush()
    return _record(db, scorer, result.row, result.scored, amount=txn["amount"], features=result.features,
                   transaction=transaction, actor=actor, reasons=result.reasons, open_case=open_case)


def score_features(db: Session, payload: dict, actor: str = "scoring-api") -> Assessment:
    """Score pre-computed features (the original request format)."""
    scorer = get_scorer()
    row_dict = dict(payload)
    step = row_dict.get("step")
    hour_source = step if step is not None else now().hour
    row_dict["hour_sin"], row_dict["hour_cos"] = (float(v) for v in hour_sin_cos(hour_source))
    row = to_model_frame([row_dict], scorer.base_columns)
    scored = scorer.score_frame(row, current_day=step // 24 if step is not None else None).iloc[0]
    features = {c: row_dict[c] for c in scorer.base_columns}
    return _record(db, scorer, row, scored, amount=payload["amount"], features=features, transaction=None, actor=actor,
                   reasons=_reasons(scorer, row, scored))


def assessment_response(a: Assessment, extra: dict | None = None) -> dict:
    body = {
        "assessment_id": a.id, "fraud_probability": a.fraud_probability, "raw_score": a.raw_score,
        "tier": a.tier, "reasons": a.reasons,
        "thresholds_used": {"t_review": a.t_review, "t_block": a.t_block},
        "model": {"name": a.model_name, "version": a.model_version},
        # Always present so clients see the same shape for every model. A model
        # without an anomaly detector (model v3) sends anomaly_score = null.
        "anomaly_score": a.anomaly_score,
        "supervised_tier": a.supervised_tier or a.tier,
        "model_stale": bool(getattr(a, "model_stale", a.fallback_applied)),
        "fallback_applied": bool(a.fallback_applied),
    }
    return {**body, **(extra or {})}


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------

def tier_counts(db: Session, since=None) -> dict:
    query = select(Assessment.tier, func.count()).group_by(Assessment.tier)
    if since is not None:
        query = query.where(Assessment.created_at >= since)
    counts = dict(db.execute(query).all())
    return {tier: int(counts.get(tier, 0)) for tier in ("ALLOW", "REVIEW", "BLOCK")}


def last_day():
    return now() - timedelta(days=1)
