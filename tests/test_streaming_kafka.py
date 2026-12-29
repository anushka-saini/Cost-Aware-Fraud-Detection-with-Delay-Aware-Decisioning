"""Against a real Kafka-compatible broker: kill the scoring worker process in
the middle of a stream, start it again, and check that every transaction is
decided and stored exactly once.

Runs only when FRAUD_TEST_KAFKA_BOOTSTRAP names a broker, for example after
``docker compose up -d redpanda``:  FRAUD_TEST_KAFKA_BOOTSTRAP=localhost:19092
"""

import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from itertools import islice
from uuid import uuid4

import pytest
from conftest import needs_model
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from fraud.config import PROJECT_ROOT
from fraud.service import db as database
from fraud.service.core import sync_model_versions
from fraud.service.policy import clear_cache, ensure_default_policy
from fraud.service.replay import load_replay
from fraud.streaming.broker import KafkaConsumer, KafkaProducer, ensure_topics
from fraud.streaming.events import encode, parse_decision
from fraud.streaming.sink import SinkWorker
from fraud.streaming.traffic import replay_events

BOOTSTRAP = os.environ.get("FRAUD_TEST_KAFKA_BOOTSTRAP")
pytestmark = [pytest.mark.kafka, pytest.mark.skipif(not BOOTSTRAP, reason="FRAUD_TEST_KAFKA_BOOTSTRAP is not set")]

EVENTS = 1500
KILL_AFTER = 200       # transactions stored before the worker is killed
TIMEOUT = 180


@pytest.fixture
def pipeline(tmp_path):
    """Topics, consumer groups and a SQLite file of this test's own, and the
    environment that points a worker process at them."""
    run = f"test-{uuid4().hex[:8]}"
    topics = {name: f"{run}-{name}" for name in ["transactions", "decisions", "transactions.dead-letter",
                                                 "decisions.dead-letter"]}
    ensure_topics(BOOTSTRAP, list(topics.values()), partitions=3)

    url = f"sqlite:///{(tmp_path / 'stream.db').as_posix()}"
    engine = database.make_engine(url)
    database.Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        sync_model_versions(db)
        ensure_default_policy(db)
    clear_cache()

    env = {**os.environ, "FRAUD_DATABASE_URL": url, "FRAUD_KAFKA_BOOTSTRAP_SERVERS": BOOTSTRAP,
           "FRAUD_TRANSACTIONS_TOPIC": topics["transactions"], "FRAUD_DECISIONS_TOPIC": topics["decisions"],
           "FRAUD_TRANSACTIONS_DEAD_LETTER_TOPIC": topics["transactions.dead-letter"],
           "FRAUD_DECISIONS_DEAD_LETTER_TOPIC": topics["decisions.dead-letter"],
           "FRAUD_SCORING_CONSUMER_GROUP": f"{run}-scoring", "FRAUD_STREAM_BATCH_SIZE": "20"}
    yield {"run": run, "topics": topics, "factory": factory, "env": env, "logs": tmp_path}
    engine.dispose()
    _delete_topics(list(topics.values()))


def _delete_topics(topics: list[str]) -> None:
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})      # kept alive until the deletions finish
    for future in admin.delete_topics(topics).values():
        future.result(timeout=30)


def _send(topic: str, run: str) -> list[str]:
    rows = load_replay()
    if not rows:
        pytest.skip("no replay data")
    producer = KafkaProducer(BOOTSTRAP, f"{run}-traffic")
    sent_at = datetime.now(UTC).isoformat()
    ids = []
    for event in islice(replay_events(rows, run), EVENTS):
        event["sent_at"] = sent_at
        producer.send(topic, encode(event), key=event["transaction"]["nameDest"].encode())
        ids.append(event["event_id"])
    producer.flush()
    return ids


def _start_scoring_worker(pipeline, attempt: int) -> subprocess.Popen:
    log = open(pipeline["logs"] / f"scoring-{attempt}.log", "wb")    # noqa: SIM115 - closed with the process
    return subprocess.Popen([sys.executable, "-m", "fraud.streaming", "score"], cwd=PROJECT_ROOT,
                            env=pipeline["env"], stdout=log, stderr=subprocess.STDOUT)


def _wait(condition, what: str, process: subprocess.Popen | None = None):
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        if process is not None and process.poll() is not None:
            pytest.fail(f"the scoring worker exited with {process.returncode} while waiting for {what}")
        time.sleep(0.05)
    pytest.fail(f"timed out waiting for {what}")


def _stored_transactions(factory) -> int:
    with factory() as db:
        return db.scalar(select(func.count()).select_from(database.Transaction)
                         .where(database.Transaction.event_id.is_not(None)))


def _stored_decisions(factory) -> int:
    with factory() as db:
        return db.scalar(select(func.count()).select_from(database.StreamDecision))


def _read_topic(topic: str, group: str, expected: int | None = None, quiet_seconds: float = 3) -> list[bytes]:
    """Every message on the topic: until ``expected`` distinct event ids have
    arrived, or until nothing new arrives for ``quiet_seconds``."""
    consumer = KafkaConsumer(BOOTSTRAP, group, [topic])
    values, seen, last_new = [], set(), time.monotonic()
    deadline = time.monotonic() + TIMEOUT
    try:
        while time.monotonic() < deadline:
            batch = consumer.poll(500, 0.5)
            for m in batch:
                values.append(m.value)
                seen.add(parse_decision(m.value).event_id if expected is not None else m.offset)
            if batch:
                last_new = time.monotonic()
            if expected is not None and len(seen) >= expected:
                break
            if expected is None and time.monotonic() - last_new > quiet_seconds:
                break
    finally:
        consumer.close()
    return values


@needs_model
def test_a_killed_scoring_worker_process_loses_and_duplicates_nothing(pipeline):
    topics, factory, run = pipeline["topics"], pipeline["factory"], pipeline["run"]
    sent = _send(topics["transactions"], run)

    first = _start_scoring_worker(pipeline, 1)
    try:
        _wait(lambda: _stored_transactions(factory) >= KILL_AFTER, f"{KILL_AFTER} stored transactions", first)
        first.kill()                                    # no shutdown handler runs
        first.wait(30)
    finally:
        if first.poll() is None:
            first.kill()
    stored_at_kill = _stored_transactions(factory)
    assert stored_at_kill < len(sent), "the worker finished before it was killed; the test proves nothing"

    second = _start_scoring_worker(pipeline, 2)
    try:
        decisions = _read_topic(topics["decisions"], f"{run}-check", expected=len(sent))
    finally:
        second.terminate()
        second.wait(30)

    # At least once on the topic: a batch decided but not committed before the kill is decided again.
    decided = [parse_decision(v) for v in decisions]
    assert {d.event_id for d in decided} == set(sent)
    by_event = {}
    for d in decided:
        by_event.setdefault(d.event_id, set()).add((d.decision, d.model["fraud_probability"]))
    assert all(len(v) == 1 for v in by_event.values()), "a repeated decision differs from the first one"

    sink = SinkWorker(KafkaConsumer(BOOTSTRAP, f"{run}-sink", [topics["decisions"]]),
                      KafkaProducer(BOOTSTRAP, f"{run}-sink"), dead_letter_topic=topics["decisions.dead-letter"],
                      session_factory=factory, batch_size=200, retry_delay=0)
    # Run until everything is stored: a new consumer group can wait seconds for its partitions.
    thread = threading.Thread(target=sink.run, kwargs={"poll_timeout": 0.5})
    thread.start()
    try:
        _wait(lambda: _stored_decisions(factory) >= len(sent), f"{len(sent)} stored decisions")
        time.sleep(3)                                   # let any repeated decisions reach the sink too
    finally:
        sink.stop()
        thread.join(60)

    with factory() as db:
        stored = list(db.scalars(select(database.StreamDecision.event_id)))
        transactions = list(db.scalars(select(database.Transaction.event_id)
                                       .where(database.Transaction.event_id.is_not(None))))
    assert sorted(stored) == sorted(sent)              # every one stored, none twice
    print(f"killed with {stored_at_kill} of {len(sent)} transactions stored; "
          f"{len(decided) - len(sent)} decisions repeated on the topic, none stored twice")
    assert sorted(transactions) == sorted(sent)
    assert _read_topic(topics["transactions.dead-letter"], f"{run}-dlq-check") == []
    assert _read_topic(topics["decisions.dead-letter"], f"{run}-dlq-check") == []
