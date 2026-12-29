"""Payment decisions: idempotent scoring, the rules, the step-up check,
batch scoring and the business KPIs."""

import csv
import hashlib
import hmac
import io
import json
import secrets
import time
import uuid
from datetime import timedelta

import numpy as np
from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraud.features import to_model_frame
from fraud.service.core import SqlHistoryStore, audit, get_scorer, last_day, online_features, score_raw
from fraud.service.db import (
    AnalystCase,
    ApiClient,
    Assessment,
    BatchJob,
    CaseNote,
    FeedbackLabel,
    PaymentDecision,
    StepUpChallenge,
    Transaction,
    now,
)
from fraud.service.decision_rules import DECISIONS, decide, decision_cost, transaction_facts
from fraud.service.policy import active_version
from fraud.service.settings import get_service_settings

PENDING = "step_up_pending"
# The decision the model's tier leads to on its own.
TIER_DECISION = {"BLOCK": "BLOCK", "REVIEW": "STEP_UP"}


def _reasons(rule_hits: list[dict], model_reasons: list[str]) -> list[dict]:
    reasons = []
    for hit in rule_hits:
        reasons.append({"source": "rule", "code": hit["rule_id"], "message": hit["description"]})
    for text in model_reasons:
        reasons.append({"source": "model", "code": "model", "message": f"The model reacted to {text}"})
    return reasons


def _model_explanation(tier: str, probability: float, t_review: float, t_block: float) -> str | None:
    score = "above 0.99" if probability > 0.99 else f"{probability:.3g}"
    if tier == "BLOCK":
        return f"the fraud score ({score}) is at or above the block threshold ({t_block:g})"
    if tier == "REVIEW":
        return f"the fraud score ({score}) is above the step-up threshold ({t_review:.3g})"
    return None


def _summary(decision: str, probability: float, tier: str, rule_hits: list[dict],
             t_review: float, t_block: float) -> str:
    """One plain sentence for the customer-facing app and the logs."""
    if decision == "APPROVE":
        return "Approved: no rule matched and the fraud score is below the step-up threshold."
    by_rule = [h["description"].rstrip(".") for h in rule_hits if h["action"] == decision]
    by_model = _model_explanation(tier, probability, t_review, t_block)
    what = "Blocked" if decision == "BLOCK" else "Verification needed"
    model_agrees = by_model is not None and TIER_DECISION.get(tier) == decision
    if by_rule and model_agrees:
        return f"{what}: {by_rule[0].lower()}, and {by_model}."
    if by_rule:
        return f"{what}: {by_rule[0].lower()}."
    return f"{what}: {by_model}."


def payment_outcome(policy: dict, txn: dict, tier: str, probability: float, features: dict,
                    model_reasons: list[str], t_review: float, t_block: float) -> dict:
    """Combine the model's tier with the policy's rules. POST /v1/decisions and
    the streaming scoring worker both decide through here."""
    decision, hits = decide(policy, tier, transaction_facts(txn, features))
    return {
        "decision": decision,
        "rule_hits": hits,
        "reasons": _reasons(hits, model_reasons),
        "summary": _summary(decision, probability, tier, hits, t_review, t_block),
    }


def request_hash(body: dict) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _otp_hash(challenge_id: str, code: str) -> str:
    return hashlib.sha256(f"{challenge_id}:{code}".encode()).hexdigest()


def _existing(db: Session, client: ApiClient, key: str, body_hash: str) -> PaymentDecision | None:
    record = db.scalar(select(PaymentDecision).where(PaymentDecision.client_id == client.id,
                                                     PaymentDecision.idempotency_key == key))
    if record is None:
        return None
    if record.request_hash != body_hash:
        raise HTTPException(409, "This Idempotency-Key was already used for a different request")
    if record.status == "processing":
        raise HTTPException(409, "A request with this Idempotency-Key is still being processed; retry shortly",
                            headers={"Retry-After": "1"})
    return record


def make_decision(db: Session, client: ApiClient, body: dict, idempotency_key: str) -> tuple[dict, bool]:
    """Decide on one payment. Returns (response body, replayed).

    The same key with the same body returns the stored answer without
    scoring again; the same key with a different body is refused (409).
    """
    started = time.perf_counter()
    body_hash = request_hash(body)
    record = _existing(db, client, idempotency_key, body_hash)
    if record is not None:
        return current_view(db, record), True

    # Reserve the key before scoring, so a concurrent duplicate cannot score the payment twice.
    record = PaymentDecision(
        id=f"d-{uuid.uuid4().hex[:20]}",
        client_id=client.id,
        idempotency_key=idempotency_key,
        request_hash=body_hash,
        client_reference=body.get("client_reference"),
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        record = _existing(db, client, idempotency_key, body_hash)
        return current_view(db, record), True

    try:
        response = _decide(db, client, record, body, started)
    except Exception:
        db.rollback()
        db.delete(db.get(PaymentDecision, record.id))      # free the key so the client can retry
        db.commit()
        raise
    return response, False


def _start_step_up(db: Session, record: PaymentDecision) -> dict:
    """Create a one-time code for the payment; returns what the client is told."""
    settings = get_service_settings()
    challenge_id = f"otp-{uuid.uuid4().hex[:16]}"
    code = f"{secrets.randbelow(10**6):06d}"
    expires = now() + timedelta(seconds=settings.otp_ttl_seconds)
    db.add(StepUpChallenge(
        id=challenge_id,
        decision_id=record.id,
        code_hash=_otp_hash(challenge_id, code),
        max_attempts=settings.otp_max_attempts,
        expires_at=expires,
    ))
    step_up = {
        "challenge_id": challenge_id,
        "channel": "sms",
        "expires_at": expires.isoformat(),
        "attempts_left": settings.otp_max_attempts,
        "verify_url": f"/v1/decisions/{record.id}/verify",
    }
    if settings.reveal_otp:
        step_up["simulated_code"] = code       # demo only: stands in for the text message
    return step_up


def _decide(db: Session, client: ApiClient, record: PaymentDecision, body: dict, started: float) -> dict:
    txn = body["transaction"]
    scorer = get_scorer()
    policy = active_version(db)
    assessment = score_raw(db, txn, actor=f"client:{client.name}", open_case=False)
    outcome = payment_outcome(policy.policy, txn, assessment.tier, assessment.fraud_probability,
                              assessment.features, assessment.reasons, scorer.t_review, scorer.t_block)
    decision = outcome["decision"]
    hits = outcome["rule_hits"]
    needs_step_up = decision == "STEP_UP"

    record.assessment_id = assessment.id
    record.decision = decision
    record.model_tier = assessment.tier
    record.model_version = scorer.version
    record.policy_version = policy.id
    record.amount = float(txn["amount"])
    record.fraud_probability = assessment.fraud_probability
    record.rule_hits = hits
    record.status = PENDING if needs_step_up else "decided"
    record.final_decision = None if needs_step_up else decision
    step_up = _start_step_up(db, record) if needs_step_up else None

    record.latency_ms = round((time.perf_counter() - started) * 1000, 2)
    record.response = {
        "decision_id": record.id,
        "decision": decision,
        "summary": outcome["summary"],
        "fraud_probability": assessment.fraud_probability,
        "reasons": outcome["reasons"],
        "rule_hits": hits,
        "model": {"name": scorer.name, "version": scorer.version, "tier": assessment.tier,
                  "thresholds": {"step_up": scorer.t_review, "block": scorer.t_block}},
        "policy_version": policy.id,
        "step_up": step_up,
        "client": client.name,
        "client_reference": record.client_reference,
        "idempotency_key": record.idempotency_key,
        "latency_ms": record.latency_ms,
        "created_at": record.created_at.isoformat(),
    }
    if decision != "APPROVE":
        detail = {
            "amount": record.amount,
            "fraud_probability": record.fraud_probability,
            "rules": [h["rule_id"] for h in hits],
            "policy_version": policy.id,
            "model_version": scorer.version,
        }
        audit(db, f"client:{client.name}", "system", f"decision.{decision.lower()}", "payment_decision",
              record.id, detail)
    db.commit()
    return current_view(db, record)


def current_view(db: Session, record: PaymentDecision) -> dict:
    """The stored answer plus where the payment stands now."""
    challenge = db.scalar(select(StepUpChallenge).where(StepUpChallenge.decision_id == record.id))
    case_id = None
    if record.assessment_id:
        case_query = select(AnalystCase.id).where(AnalystCase.assessment_id == record.assessment_id)
        case_id = db.scalar(case_query)
    view = {**record.response, "status": record.status, "final_decision": record.final_decision,
            "case_id": case_id}
    if challenge is not None and view.get("step_up"):
        attempts_left = max(0, challenge.max_attempts - challenge.attempts)
        view["step_up"] = {**view["step_up"], "status": challenge.status, "attempts_left": attempts_left}
    return view


def get_decision(db: Session, client: ApiClient | None, decision_id: str) -> PaymentDecision:
    record = db.get(PaymentDecision, decision_id)
    missing = record is None or record.status == "processing"
    other_clients = record is not None and client is not None and record.client_id != client.id
    if missing or other_clients:
        raise HTTPException(404, "Decision not found")
    expire_step_ups(db)
    db.refresh(record)
    return record


def _open_case(db: Session, record: PaymentDecision, why: str) -> int:
    assessment = db.get(Assessment, record.assessment_id)
    case = db.scalar(select(AnalystCase).where(AnalystCase.assessment_id == assessment.id))
    if case is None:
        case = AnalystCase(assessment_id=assessment.id, amount=assessment.amount,
                           fraud_probability=assessment.fraud_probability)
        db.add(case)
        db.flush()
    db.add(CaseNote(case_id=case.id, author="system", note=why))
    return case.id


def _settle_failed(db: Session, record: PaymentDecision, challenge: StepUpChallenge, outcome: str,
                   why: str) -> int:
    challenge.status = outcome
    challenge.resolved_at = now()
    record.status = f"step_up_{outcome}"
    record.final_decision = "BLOCK"
    case_id = _open_case(db, record, why)
    audit(db, "system", "system", f"step_up.{outcome}", "payment_decision", record.id,
          {"case_id": case_id, "attempts": challenge.attempts, "amount": record.amount})
    return case_id


def expire_step_ups(db: Session) -> int:
    """Codes not entered in time count as abandoned: each opens an analyst case."""
    stale = db.scalars(select(StepUpChallenge).where(StepUpChallenge.status == "pending",
                                                     StepUpChallenge.expires_at < now())).all()
    why = "Step-up check abandoned: the one-time code was not entered in time. The payment is held."
    for challenge in stale:
        _settle_failed(db, challenge.decision, challenge, "abandoned", why)
    if stale:
        db.commit()
    return len(stale)


def verify(db: Session, client: ApiClient, decision_id: str, code: str | None, abandoned: bool) -> dict:
    record = get_decision(db, client, decision_id)
    challenge = db.scalar(select(StepUpChallenge).where(StepUpChallenge.decision_id == record.id))
    if challenge is None:
        raise HTTPException(409, f"Decision {decision_id} was {record.decision}; there is nothing to verify")
    if challenge.status != "pending":
        raise HTTPException(409, f"This step-up check is already {challenge.status}")

    result = {"decision_id": record.id}
    if abandoned:
        case_id = _settle_failed(db, record, challenge, "abandoned",
                                 "Step-up check abandoned by the customer. The payment is held.")
        result.update(result="abandoned", case_id=case_id)
    elif hmac.compare_digest(challenge.code_hash, _otp_hash(challenge.id, code or "")):
        challenge.status = "passed"
        challenge.resolved_at = now()
        challenge.attempts += 1
        record.status = "verified"
        record.final_decision = "APPROVE"
        label = _record_label(db, record, is_fraud=False, note="step-up check passed")
        audit(db, "system", "system", "step_up.passed", "payment_decision", record.id,
              {"attempts": challenge.attempts, "amount": record.amount})
        result.update(result="passed", label=label)
    else:
        challenge.attempts += 1
        left = challenge.max_attempts - challenge.attempts
        if left > 0:
            result.update(result="wrong_code", attempts_left=left)
        else:
            why = f"Step-up check failed: {challenge.attempts} wrong codes. The payment is held."
            case_id = _settle_failed(db, record, challenge, "failed", why)
            result.update(result="failed", case_id=case_id)
    db.commit()
    return {**result, "status": record.status, "final_decision": record.final_decision}


def _record_label(db: Session, record: PaymentDecision, is_fraud: bool, note: str) -> dict:
    """Store the outcome as a feedback label. It can be used for training
    only once it has matured (FRAUD_LABEL_MATURITY_DAYS after the payment)."""
    assessment = db.get(Assessment, record.assessment_id)
    txn = assessment.transaction
    db.add(FeedbackLabel(transaction_id=str(txn.id), is_fraud=int(is_fraud), source="customer",
                         transaction_step=txn.step, decided_step=txn.step, note=note))
    maturity = get_service_settings().label_maturity_days
    return {
        "transaction_id": str(txn.id),
        "is_fraud": is_fraud,
        "source": "customer",
        "usable_for_training_from_step": int(txn.step + maturity * 24),
        "label_maturity_days": maturity,
    }


def on_case_decided(db: Session, assessment_id: str, action: str):
    """An analyst's verdict on a held payment settles it."""
    record = db.scalar(select(PaymentDecision).where(PaymentDecision.assessment_id == assessment_id))
    if record is None or action not in ("approve", "decline"):
        return
    record.status = "approved_by_analyst" if action == "approve" else "declined_by_analyst"
    record.final_decision = "APPROVE" if action == "approve" else "BLOCK"


REQUIRED_COLUMNS = ["step", "type", "amount", "nameDest", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                    "newbalanceDest"]
LABEL_COLUMNS = ("isFraud", "actual_fraud", "is_fraud")
LABEL_VALUES = ("0", "1", "0.0", "1.0")
FLOAT_COLUMNS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
ERRORS_SHOWN = 10


def _parse_row(row: dict, label: str | None) -> dict:
    """One CSV row as a raw transaction. Raises ValueError (or TypeError) for a bad row."""
    txn = {
        "step": int(float(row["step"])),
        "type": row["type"].strip().upper(),
        "nameDest": row["nameDest"].strip(),
        "nameOrig": (row.get("nameOrig") or "").strip() or None,
    }
    for column in FLOAT_COLUMNS:
        txn[column] = float(row[column])
    if txn["type"] not in TYPES or not txn["nameDest"] or txn["step"] < 0 or txn["amount"] < 0:
        raise ValueError
    if label and row[label] not in LABEL_VALUES:
        raise ValueError
    return txn


def parse_batch(text: str, max_rows: int) -> tuple[list[dict], list[dict], str | None]:
    """Read the uploaded CSV. Returns (transactions, original rows, label column)."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    columns = reader.fieldnames or []
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise HTTPException(422, f"The CSV is missing columns: {missing}. Required: {REQUIRED_COLUMNS}")
    label = next((c for c in LABEL_COLUMNS if c in columns), None)
    txns, originals, errors = [], [], []
    for number, row in enumerate(reader, start=1):
        if number > max_rows:
            raise HTTPException(413, f"At most {max_rows:,} rows per batch")
        try:
            txn = _parse_row(row, label)
        except (TypeError, ValueError):
            errors.append(number)
            continue
        txns.append(txn)
        originals.append(row)
    if errors:
        shown = ", ".join(str(e) for e in errors[:ERRORS_SHOWN])
        if len(errors) > ERRORS_SHOWN:
            shown += ", ..."
        raise HTTPException(422, f"{len(errors)} rows could not be read (rows {shown}). "
                                 f"Types must be one of {list(TYPES)}; numbers must be numbers; labels 0 or 1.")
    if not txns:
        raise HTTPException(422, "The CSV has no rows")
    return txns, originals, label


def score_batch(db: Session, txns: list[dict], policy: dict) -> list[dict]:
    """Decide on every row, in file order, without storing anything.

    Recipient history comes from the service's feature store plus the
    earlier rows of the same file, so a file of past transactions is scored
    as if it had arrived one payment at a time.
    """
    scorer = get_scorer()
    store = SqlHistoryStore(db)
    history = {}
    features = []
    for txn in txns:
        recipient = txn["nameDest"]
        if recipient not in history:
            history[recipient] = store.get(recipient)
        steps, amounts = history[recipient]
        features.append(online_features(txn, steps, amounts))
        steps.append(txn["step"])
        amounts.append(txn["amount"])
    frame = to_model_frame(features, scorer.base_columns)
    last_day_in_file = max(t["step"] for t in txns) // 24
    scored = scorer.score_frame(frame, current_day=last_day_in_file)
    results = []
    for i, txn in enumerate(txns):
        tier = scored["tier"].iat[i]
        decision, hits = decide(policy, tier, transaction_facts(txn, features[i]))
        model_reasons = scorer.top_reasons(frame.iloc[[i]]) if tier != "ALLOW" else []
        results.append({
            "decision": decision,
            "fraud_probability": float(scored["fraud_probability"].iat[i]),
            "model_tier": tier,
            "rule_hits": [h["rule_id"] for h in hits],
            "reasons": [r["message"] for r in _reasons(hits, model_reasons)],
        })
    return results


def batch_summary(txns: list[dict], results: list[dict], labels: list[int] | None, costs: dict) -> dict:
    decisions = np.array([r["decision"] for r in results])
    amounts = np.array([t["amount"] for t in txns])
    by_decision = {}
    for d in DECISIONS:
        chosen = decisions == d
        by_decision[d] = {"count": int(chosen.sum()), "amount": float(amounts[chosen].sum())}
    rule_matches = {}
    for r in results:
        for rule in r["rule_hits"]:
            rule_matches[rule] = rule_matches.get(rule, 0) + 1
    summary = {"rows": len(results), "decisions": by_decision, "rule_matches": rule_matches}
    if labels is not None:
        is_fraud = np.array(labels, dtype=bool)
        blocked = decisions == "BLOCK"
        stepped_up = decisions == "STEP_UP"
        approved_fraud = (decisions == "APPROVE") & is_fraud
        summary["with_labels"] = {
            "fraud": int(is_fraud.sum()),
            "fraud_blocked": int((blocked & is_fraud).sum()),
            "fraud_stepped_up": int((stepped_up & is_fraud).sum()),
            "fraud_approved": int(approved_fraud.sum()),
            "fraud_amount_approved": float(amounts[approved_fraud].sum()),
            "legitimate_blocked": int((blocked & ~is_fraud).sum()),
            "legitimate_stepped_up": int((stepped_up & ~is_fraud).sum()),
            "cost": decision_cost(decisions, is_fraud, amounts, costs),
            "cost_assumptions": costs,
        }
    return summary


RESULT_COLUMNS = ["decision", "fraud_probability", "model_tier", "rule_hits", "reasons"]


def _results_csv(originals: list[dict], results: list[dict]) -> str:
    """The uploaded rows with the decision columns added."""
    out = io.StringIO()
    columns = list(originals[0].keys())
    writer = csv.writer(out)
    writer.writerow(["row", *columns, *RESULT_COLUMNS])
    for number, (row, r) in enumerate(zip(originals, results, strict=True), start=1):
        added = [r["decision"], f"{r['fraud_probability']:.6g}", r["model_tier"], ";".join(r["rule_hits"]),
                 " | ".join(r["reasons"])]
        writer.writerow([number, *(row[c] for c in columns), *added])
    return out.getvalue()


def run_batch(db: Session, text: str, filename: str, submitted_by: str) -> BatchJob:
    settings = get_service_settings()
    txns, originals, label = parse_batch(text, settings.batch_max_rows)
    policy = active_version(db)
    results = score_batch(db, txns, policy.policy)
    labels = [int(float(row[label])) for row in originals] if label else None
    summary = batch_summary(txns, results, labels, policy.policy["costs"])
    summary["label_column"] = label

    job = BatchJob(
        id=f"b-{uuid.uuid4().hex[:16]}",
        submitted_by=submitted_by,
        filename=filename[:128],
        row_count=len(txns),
        policy_version=policy.id,
        model_version=get_scorer().version,
        summary=summary,
        result_csv=_results_csv(originals, results),
    )
    db.add(job)
    db.commit()
    return job


def batch_row(job: BatchJob) -> dict:
    return {
        "batch_id": job.id,
        "submitted_by": job.submitted_by,
        "filename": job.filename,
        "rows": job.row_count,
        "policy_version": job.policy_version,
        "model_version": job.model_version,
        "summary": job.summary,
        "created_at": job.created_at.isoformat(),
        "results_url": f"/ops/batch/{job.id}/results.csv",
    }


def _p95(values: list[float]) -> float | None:
    return float(np.percentile(values, 95)) if values else None


FIRST_DECISION = {"ALLOW": "APPROVE", "REVIEW": "STEP_UP", "BLOCK": "BLOCK"}


def business_kpis(db: Session) -> dict:
    """The figures a fraud manager watches, with what each one counts.

    Every scored payment is included. Payments decided by the decisions API
    use their decision; payments scored through the older endpoints (and the
    live feed) use the model's tier, with REVIEW counted as a step-up.
    """
    expire_step_ups(db)
    rows = db.execute(
        select(Assessment.id, Assessment.tier, Assessment.amount, Transaction.true_label,
               PaymentDecision.decision, PaymentDecision.final_decision, AnalystCase.status)
        .outerjoin(Transaction, Assessment.transaction_id == Transaction.id)
        .outerjoin(PaymentDecision, PaymentDecision.assessment_id == Assessment.id)
        .outerjoin(AnalystCase, AnalystCase.assessment_id == Assessment.id)).all()

    total = len(rows)
    step_ups = blocked = 0
    prevented = 0.0
    blocked_known = blocked_legit = 0
    for _, tier, amount, true_label, decision, final, case_status in rows:
        # Payments from the decisions API have a decision; the others only a tier.
        first = decision or FIRST_DECISION[tier]
        step_ups += first == "STEP_UP"
        declined = case_status == "declined"
        if decision:
            is_block = final == "BLOCK"
            stopped = is_block
        else:
            is_block = tier == "BLOCK"
            stopped = is_block or declined
        if stopped and (true_label == 1 or declined):
            prevented += amount
        if is_block:
            blocked += 1
            outcome_known = true_label is not None or case_status in ("approved", "declined")
            if outcome_known:
                blocked_known += 1
                blocked_legit += true_label == 0 or case_status == "approved"

    queue_total = func.coalesce(func.sum(AnalystCase.amount), 0.0)
    waiting = AnalystCase.status.in_(("open", "escalated"))
    queue_cases, queue_amount = db.execute(select(func.count(), queue_total).where(waiting)).one()
    since = last_day()
    closed_today = AnalystCase.closed_at >= since
    decided_today = db.scalar(select(func.count()).select_from(AnalystCase).where(closed_today)) or 0
    analysts_today = db.scalar(select(func.count(func.distinct(AnalystCase.decided_by))).where(closed_today)) or 0
    timed = PaymentDecision.latency_ms.is_not(None)
    latencies = list(db.scalars(select(PaymentDecision.latency_ms).where(timed)))
    recent = list(db.scalars(select(PaymentDecision.latency_ms).where(timed, PaymentDecision.created_at >= since)))
    by_status = select(StepUpChallenge.status, func.count()).group_by(StepUpChallenge.status)
    challenges = dict(db.execute(by_status).all())
    settled = sum(challenges.get(s, 0) for s in ("passed", "failed", "abandoned"))
    decisions_query = (select(PaymentDecision.decision, func.count())
                       .where(PaymentDecision.decision.is_not(None))
                       .group_by(PaymentDecision.decision))
    latency_sample = recent or latencies
    return {
        "fraud_loss_prevented": {
            "value": prevented, "unit": "amount",
            "definition": "Amount of stopped payments (blocked, held after a failed step-up, or declined by an analyst) "
                          "that are confirmed fraud: by the replayed data's known label or by an analyst's decline."},
        "money_at_risk_in_queue": {
            "value": float(queue_amount), "unit": "amount", "cases": int(queue_cases),
            "definition": "Amount of the payments waiting in the analyst queue (open or escalated cases)."},
        "step_up_rate": {
            "value": step_ups / total if total else None, "unit": "share", "count": step_ups, "of": total,
            "definition": "Share of scored payments that were asked for a one-time code "
                          "(REVIEW tier for the older endpoints)."},
        "step_up_outcomes": {"value": challenges, "settled": settled,
                             "pass_rate": challenges.get("passed", 0) / settled if settled else None},
        "false_block_rate": {
            "value": blocked_legit / blocked_known if blocked_known else None, "unit": "share",
            "count": blocked_legit, "of": blocked_known, "blocked": blocked,
            "definition": "Of blocked payments whose outcome is known (a label or an analyst's verdict), the share that were "
                          "legitimate."},
        "analyst_workload": {
            "value": int(queue_cases), "unit": "cases", "decided_last_24h": int(decided_today),
            "analysts_active_last_24h": int(analysts_today),
            "per_analyst_last_24h": decided_today / analysts_today if analysts_today else None,
            "definition": "Open and escalated cases, and cases closed in the last 24 hours."},
        "p95_decision_ms": {
            "value": _p95(latency_sample), "unit": "ms", "count": len(latency_sample),
            "window": "last 24 hours" if recent else "all time",
            "definition": "95th percentile of the time POST /v1/decisions spent on a payment, "
                          "measured inside the service."},
        "decisions_api": {
            "count": len(latencies),
            "by_decision": dict(db.execute(decisions_query).all())},
        "scored_payments": total,
    }
