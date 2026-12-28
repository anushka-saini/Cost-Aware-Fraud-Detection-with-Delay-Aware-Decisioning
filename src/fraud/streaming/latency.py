"""Measure the streaming pipeline: send traffic at set rates and time each
transaction from the generator's send to the sink's database write.

Run inside the stack (it needs the broker and the database), with no other
traffic running:  python -m fraud.streaming measure
"""

import os
import time
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import func, select

from fraud.service.db import SessionLocal, StreamDecision, engine
from fraud.service.settings import get_service_settings
from fraud.streaming.broker import KafkaProducer
from fraud.streaming.traffic import send_traffic

# (name, base rate, cap, average seconds between bursts; 0 = steady)
SCENARIOS = [("steady_10", 10, 10, 0), ("bursts_50_to_200", 50, 200, 20), ("steady_100", 100, 100, 0),
             ("steady_200", 200, 200, 0)]


def _percentiles(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max())}


def wait_for_decisions(run_id: str, expected: int, timeout: float = 120) -> list[StreamDecision]:
    pattern = f"{run_id}-%"
    deadline = time.monotonic() + timeout
    while True:
        with SessionLocal() as db:
            stored = db.scalar(select(func.count()).select_from(StreamDecision).where(StreamDecision.event_id.like(pattern)))
            if stored >= expected or time.monotonic() > deadline:
                return list(db.scalars(select(StreamDecision).where(StreamDecision.event_id.like(pattern))))
        time.sleep(1)


def run_scenario(name: str, rate: float, max_rate: float, burst_every: float, seconds: float) -> dict:
    settings = get_service_settings()
    run_id = f"latency-{name.replace('_', '')}-{datetime.now(UTC):%H%M%S}"
    producer = KafkaProducer(settings.kafka_bootstrap_servers, "latency-measurement")
    sent = send_traffic(producer, settings.transactions_topic, rate=rate, max_rate=max_rate, burst_every=burst_every,
                        limit=int(rate * seconds), run_id=run_id, seed=11, report_every=3600)
    rows = wait_for_decisions(run_id, sent)
    sent_times = [r.sent_at for r in rows if r.sent_at is not None]
    span = (max(sent_times) - min(sent_times)).total_seconds() if len(sent_times) > 1 else 0
    return {
        "name": name, "base_rate": rate, "max_rate": max_rate, "burst_every_seconds": burst_every or None,
        "sent": sent, "stored": len(rows), "achieved_rate": round(len(rows) / span, 1) if span else None,
        "send_to_stored_ms": _percentiles([(r.stored_at - r.sent_at).total_seconds() * 1000 for r in rows if r.sent_at]),
        "scoring_ms_per_transaction": _percentiles([r.scoring_ms for r in rows if r.scoring_ms is not None]),
    }


def measure(seconds: float = 60, pause: float = 10) -> dict:
    settings = get_service_settings()
    results = []
    for name, rate, max_rate, burst_every in SCENARIOS:
        results.append(run_scenario(name, rate, max_rate, burst_every, seconds))
        time.sleep(pause)
    return {
        "what": "time from the traffic generator's send to the sink worker's database write, per transaction",
        "seconds_per_scenario": seconds,
        "setup": {"scoring_workers": 1, "sink_workers": 1, "topic_partitions": settings.topic_partitions,
                  "batch_size": settings.stream_batch_size, "poll_seconds": settings.stream_poll_seconds,
                  "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "cpus": os.cpu_count(),
                  "database": engine.dialect.name},
        "scenarios": results,
    }
