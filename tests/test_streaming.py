"""The streaming pipeline: message validation, the traffic generator, and the
scoring and sink workers on an in-memory broker.

The scoring worker must decide exactly as POST /v1/decisions does, and a
worker stopped mid-stream must not lose or duplicate a decision.
"""

import json
from collections import Counter
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from conftest import needs_model
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from fraud.service import db as database
from fraud.service.policy import clear_cache, ensure_default_policy
from fraud.service.replay import load_replay
from fraud.service.settings import DEMO_API_KEY
from fraud.streaming import scoring
from fraud.streaming.broker import MemoryBroker
from fraud.streaming.events import InvalidMessage, encode, parse_transaction
from fraud.streaming.scoring import ScoringWorker
from fraud.streaming.sink import SinkWorker, outcome
from fraud.streaming.traffic import arrival_times, replay_events

TRANSACTIONS, DECISIONS = "transactions", "decisions"
DEAD_TRANSACTIONS, DEAD_DECISIONS = "transactions.dead-letter", "decisions.dead-letter"
ROWS = 130          # the first replay rows include approvals, step-ups and blocks


class Crash(BaseException):
    """Stands in for the process being killed: no handler catches it."""


def separate_database():
    """A second, empty database with the starting policy, for running the
    workers on the same history the API saw."""
    engine = database.make_engine("sqlite:///:memory:")
    database.Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        ensure_default_policy(db)
    clear_cache()
    return factory


def events(rows: list[dict], prefix: str = "e") -> list[dict]:
    return [{"event_id": f"{prefix}-{i:04d}", "transaction": {k: v for k, v in r.items() if k != "actual_fraud"},
             "label": r["actual_fraud"]} for i, r in enumerate(rows)]


def load(broker: MemoryBroker, items: list[dict]) -> None:
    for item in items:
        broker.append(TRANSACTIONS, encode(item), key=item["transaction"]["nameDest"].encode())


def scoring_worker(broker, factory, producer=None, consumer=None, batch_size=16) -> ScoringWorker:
    return ScoringWorker(consumer or broker.consumer("scoring", [TRANSACTIONS]), producer or broker.producer(),
                         decisions_topic=DECISIONS, dead_letter_topic=DEAD_TRANSACTIONS, session_factory=factory,
                         batch_size=batch_size, retry_delay=0)


def sink_worker(broker, factory, consumer=None, batch_size=16) -> SinkWorker:
    return SinkWorker(consumer or broker.consumer("sink", [DECISIONS]), broker.producer(),
                      dead_letter_topic=DEAD_DECISIONS, session_factory=factory, batch_size=batch_size, retry_delay=0)


def run_pipeline(broker, factory):
    scoring_worker(broker, factory).run(idle_exit_seconds=0, poll_timeout=0)
    return sink_worker(broker, factory).run(idle_exit_seconds=0, poll_timeout=0)


def stored(factory) -> dict:
    with factory() as db:
        return {d.event_id: (d.decision, d.fraud_probability, d.outcome, d.case_id is not None)
                for d in db.scalars(select(database.StreamDecision))}



GOOD = {"event_id": "e-1", "transaction": {"step": 340, "type": "TRANSFER", "amount": 10.0, "nameDest": "C1",
                                           "oldbalanceOrg": 10.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0,
                                           "newbalanceDest": 0.0}}


def test_a_valid_transaction_message_parses():
    event = parse_transaction(json.dumps(GOOD).encode())
    assert event.event_id == "e-1" and event.transaction.amount == 10.0 and event.label is None


@pytest.mark.parametrize(("value", "reason"), [
    (b"{not json", "not JSON"),
    (json.dumps({"event_id": "e-1"}).encode(), "transaction: Field required"),
    (json.dumps({**GOOD, "transaction": {**GOOD["transaction"], "amount": -5}}).encode(), "transaction.amount"),
    (json.dumps({**GOOD, "transaction": {**GOOD["transaction"], "type": "GIFT"}}).encode(), "transaction.type"),
    (b'{"event_id": "e-1", "transaction": {"step": 1, "type": "PAYMENT", "amount": 1, "nameDest": "M1",'
     b' "oldbalanceOrg": NaN, "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}}', "oldbalanceOrg is not a finite"),
])
def test_a_bad_message_is_rejected_with_its_reason(value, reason):
    with pytest.raises(InvalidMessage, match=reason):
        parse_transaction(value)


def per_second(times: list[float]) -> np.ndarray:
    return np.bincount(np.floor(times).astype(int))[:-1]


def test_traffic_arrives_near_the_base_rate_with_bursts():
    gen = arrival_times(50, burst_every=30, max_rate=200, seed=7)
    times = [next(gen) for _ in range(60_000)]
    counts = per_second(times)
    assert 50 < counts.mean() < 120             # bursts lift the average above the base rate
    assert counts.max() > 120                   # at least one burst well above it
    steady = per_second([t for t, _ in zip(arrival_times(50, burst_every=0, seed=7), range(30_000), strict=False)])
    assert 45 < steady.mean() < 55 and steady.max() < 100


def test_bursts_never_exceed_the_cap():
    gen = arrival_times(150, burst_every=5, max_rate=200, seed=3)
    counts = per_second([next(gen) for _ in range(100_000)])
    assert counts.mean() < 200 and np.percentile(counts, 99) < 240      # Poisson noise around the cap


def test_the_replay_loops_forward_in_whole_days():
    rows = [{"step": 337, "nameDest": "C1", "actual_fraud": 0}, {"step": 360, "nameDest": "C2", "actual_fraud": 1}]
    first = [e for e, _ in zip(replay_events(rows, "run"), range(6), strict=False)]
    assert [e["transaction"]["step"] for e in first] == [337, 360, 361, 384, 385, 408]
    assert len({e["event_id"] for e in first}) == 6 and "actual_fraud" not in first[0]["transaction"]
    assert [e["label"] for e in first[:2]] == [0, 1]


def test_a_step_up_outcome_depends_on_the_simulated_customer():
    def event(decision, label):
        return type("E", (), {"decision": decision, "label": label})()
    assert outcome(event("STEP_UP", 0)) == "verified"
    assert outcome(event("STEP_UP", 1)) == "held" and outcome(event("STEP_UP", None)) == "held"
    assert outcome(event("BLOCK", 0)) == "blocked" and outcome(event("APPROVE", 1)) == "approved"



@needs_model
def test_the_scoring_worker_decides_exactly_like_the_decisions_api(client, admin, approver):
    rows = load_replay()[:ROWS]
    # A policy that makes rules matter: one recipient blocked, the whole-balance rule on.
    policy = client.get("/ops/policy", headers=admin).json()["active"]["policy"]
    policy["lists"]["blocked_recipients"] = [rows[3]["nameDest"]]
    for rule in policy["rules"]:
        if rule["id"] == "whole_balance_drained":
            rule["enabled"] = True
    version = client.post("/ops/policy/proposals", json={"policy": policy, "summary": "parity check"},
                          headers=admin).json()["version"]
    assert client.post(f"/ops/policy/proposals/{version}/approve", json={"note": "parity check"},
                       headers=approver).status_code == 200
    clear_cache()

    api = []
    for i, item in enumerate(events(rows)):
        response = client.post("/v1/decisions", json={"transaction": item["transaction"]},
                               headers={"X-API-Key": DEMO_API_KEY, "Idempotency-Key": f"parity-{i}"})
        assert response.status_code == 201, response.text
        api.append(response.json())

    factory = separate_database()
    with database.SessionLocal() as source, factory() as target:
        active = source.scalar(select(database.PolicyVersion).where(database.PolicyVersion.status == "active"))
        target.query(database.PolicyVersion).delete()
        target.add(database.PolicyVersion(id=active.id, status="active", policy=active.policy, summary=active.summary,
                                          proposed_by=active.proposed_by, proposed_at=active.proposed_at))
        target.commit()
    clear_cache()
    broker = MemoryBroker()
    load(broker, events(rows))
    scoring_worker(broker, factory, batch_size=50).run(idle_exit_seconds=0, poll_timeout=0)
    streamed = broker.values(DECISIONS)

    assert len(streamed) == len(api) == ROWS
    for a, s in zip(api, streamed, strict=True):
        assert (s["decision"], s["model"]["fraud_probability"]) == (a["decision"], a["fraud_probability"]), s["event_id"]
        assert s["model"]["tier"] == a["model"]["tier"] and s["policy_version"] == a["policy_version"]
        assert s["rule_hits"] == a["rule_hits"] and s["reasons"] == a["reasons"] and s["summary"] == a["summary"]
    mix = Counter(a["decision"] for a in api)
    assert set(mix) == {"APPROVE", "STEP_UP", "BLOCK"}, mix                      # every decision is covered
    assert any(a["rule_hits"] for a in api)                                      # and so are the rules



@pytest.fixture
def stream_rows():
    rows = load_replay()[:80]
    if not rows:
        pytest.skip("no replay data")
    return rows


@needs_model
@pytest.mark.parametrize("crash_at", ["before_decisions_are_sent", "before_offsets_are_committed"])
def test_a_stopped_scoring_worker_loses_and_duplicates_nothing(client, stream_rows, crash_at):
    items = events(stream_rows)

    reference_factory = separate_database()
    reference = MemoryBroker()
    load(reference, items)
    run_pipeline(reference, reference_factory)
    expected = stored(reference_factory)

    factory = separate_database()
    broker = MemoryBroker()
    load(broker, items[:10])
    broker.append(TRANSACTIONS, b"{not json")                       # bad messages mid-stream
    load(broker, items[10:30])
    broker.append(TRANSACTIONS, encode({**items[0], "event_id": "bad-amount",
                                        "transaction": {**items[0]["transaction"], "amount": -1}}))
    load(broker, items[30:])

    producer, consumer = broker.producer(), broker.consumer("scoring", [TRANSACTIONS])
    batches = {"n": 0}
    if crash_at == "before_decisions_are_sent":
        real_flush = producer.flush

        def flush():
            if producer.pending and any(t == DECISIONS for t, _, _ in producer.pending):
                batches["n"] += 1
                if batches["n"] == 3:
                    raise Crash
            real_flush()
        producer.flush = flush
    else:
        real_commit = consumer.commit

        def commit(messages):
            batches["n"] += 1
            if batches["n"] == 3:
                raise Crash
            real_commit(messages)
        consumer.commit = commit

    with pytest.raises(Crash):
        scoring_worker(broker, factory, producer=producer, consumer=consumer).run(idle_exit_seconds=0, poll_timeout=0)
    scoring_worker(broker, factory).run(idle_exit_seconds=0, poll_timeout=0)       # the restart

    sink_consumer = broker.consumer("sink", [DECISIONS])
    real_sink_commit, sink_batches = sink_consumer.commit, {"n": 0}

    def sink_commit(messages):
        sink_batches["n"] += 1
        if sink_batches["n"] == 2:
            raise Crash                  # stored in the database, offsets not committed yet
        real_sink_commit(messages)
    sink_consumer.commit = sink_commit
    with pytest.raises(Crash):
        sink_worker(broker, factory, consumer=sink_consumer).run(idle_exit_seconds=0, poll_timeout=0)
    counts = sink_worker(broker, factory).run(idle_exit_seconds=0, poll_timeout=0)

    assert stored(factory) == expected                     # nothing lost, nothing duplicated, same decisions
    assert len(expected) == len(items)
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(database.Transaction)) == len(items)
        cases = db.scalar(select(func.count()).select_from(database.AnalystCase))
    assert cases == sum(1 for v in expected.values() if v[3])
    assert counts["duplicates"] > 0                        # the sink's replayed batch was skipped
    sent = len(broker.values(DECISIONS))
    if crash_at == "before_offsets_are_committed":
        assert sent > len(items)                           # the batch was sent again after the restart
    else:
        assert sent == len(items)                          # nothing had been sent; the restart sent it once
    dead = broker.values(DEAD_TRANSACTIONS)
    assert [d["reason"] for d in dead] == ["invalid", "invalid"]
    assert "not JSON" in dead[0]["detail"] and "transaction.amount" in dead[1]["detail"]


@needs_model
def test_one_message_that_breaks_scoring_goes_to_the_dead_letter_topic(client, stream_rows, monkeypatch):
    items = events(stream_rows[:20])
    poison = items[5]["event_id"]
    real = scoring.decide_events

    def decide_events(db, batch):
        if any(e.event_id == poison for e in batch):
            raise ValueError("cannot score this one")
        return real(db, batch)
    monkeypatch.setattr(scoring, "decide_events", decide_events)

    factory = separate_database()
    broker = MemoryBroker()
    load(broker, items)
    counts = scoring_worker(broker, factory, batch_size=10).run(idle_exit_seconds=0, poll_timeout=0)
    decided = sorted(d["event_id"] for d in broker.values(DECISIONS))
    assert decided == sorted(i["event_id"] for i in items if i["event_id"] != poison)
    [dead] = broker.values(DEAD_TRANSACTIONS)
    assert dead["reason"] == "failed" and "cannot score this one" in dead["detail"]
    assert json.loads(dead["value"])["event_id"] == poison
    assert counts["dead_letters"] == 1


@needs_model
def test_a_temporary_database_error_is_retried(client, stream_rows, monkeypatch):
    items = events(stream_rows[:20])
    real, calls = scoring.decide_events, {"n": 0}

    def decide_events(db, batch):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))
        return real(db, batch)
    monkeypatch.setattr(scoring, "decide_events", decide_events)

    factory = separate_database()
    broker = MemoryBroker()
    load(broker, items)
    counts = scoring_worker(broker, factory, batch_size=50).run(idle_exit_seconds=0, poll_timeout=0)
    assert counts["retries"] == 1 and counts["dead_letters"] == 0
    assert len(broker.values(DECISIONS)) == len(items)


@needs_model
def test_the_sink_writes_cases_and_audit_entries_for_streamed_traffic(client, stream_rows):
    factory = separate_database()
    broker = MemoryBroker()
    load(broker, events(stream_rows))
    counts = run_pipeline(broker, factory)
    with factory() as db:
        decisions = list(db.scalars(select(database.StreamDecision)))
        held = [d for d in decisions if d.outcome == "held"]
        assert counts["stored"] == len(decisions) == len(stream_rows)
        assert all(d.case_id is not None for d in held) and counts["cases"] == len(held)
        assert db.scalar(select(func.count()).select_from(database.Assessment)) == len(decisions)
        flagged = sum(1 for d in decisions if d.decision != "APPROVE")
        assert db.scalar(select(func.count()).select_from(database.AuditLog)
                         .where(database.AuditLog.action.like("stream.%"))) == flagged


@needs_model
def test_the_live_feed_reads_streamed_decisions_from_the_database(client, analyst, stream_rows):
    items = events(stream_rows[:40])
    sent = datetime.now(UTC) - timedelta(seconds=1)
    for item in items:
        item["sent_at"] = sent.isoformat()
    broker = MemoryBroker()
    load(broker, items)
    run_pipeline(broker, database.SessionLocal)

    assert client.get("/ops/stream/decisions").status_code == 401
    page = client.get("/ops/stream/decisions", params={"limit": 10}, headers=analyst).json()
    ids = [d["id"] for d in page["decisions"]]
    assert len(ids) == 10 and ids == sorted(ids, reverse=True) and page["last_id"] == ids[0]
    newer = client.get("/ops/stream/decisions", params={"after": ids[-1]}, headers=analyst).json()
    assert [d["id"] for d in newer["decisions"]] == ids[:-1]
    assert client.get("/ops/stream/decisions", params={"after": ids[0]}, headers=analyst).json() == {"decisions": [],
                                                                                                    "last_id": ids[0]}

    summary = client.get("/ops/stream/summary", headers=analyst).json()
    assert summary["total"] == 40 and summary["active"]
    window = summary["window"]
    assert window["decisions"] == 40 and sum(window["by_decision"].values()) == 40
    assert sum(window["by_outcome"].values()) == 40
    assert window["send_to_stored_ms"]["p50"] >= 1000
