"""Traffic generator: replays held-out transactions into the transactions topic.

Arrivals are random (exponential gaps) around a base rate, with bursts: every
``burst_every`` seconds on average the rate jumps two to five times for a few
seconds, up to ``max_rate``. Each pass over the replay file moves the steps
forward by whole days, so later passes keep the hour of day and stay in time
order.
"""

import logging
import random
import time
from collections.abc import Iterator
from datetime import UTC, datetime

from fraud.service.stream import load_replay
from fraud.streaming.broker import Producer
from fraud.streaming.events import encode

logger = logging.getLogger("fraud.streaming")
BURST_SECONDS = (3.0, 10.0)
BURST_MULTIPLIER = (2.0, 5.0)


def arrival_times(rate: float, *, burst_every: float = 30.0, max_rate: float = 200.0,
                  seed: int | None = None) -> Iterator[float]:
    """Seconds from the start at which each transaction is sent."""
    rng = random.Random(seed)
    t = 0.0
    next_burst = rng.expovariate(1 / burst_every) if burst_every > 0 else float("inf")
    burst_end, multiplier = 0.0, 1.0
    while True:
        if t >= next_burst:
            burst_end = t + rng.uniform(*BURST_SECONDS)
            multiplier = rng.uniform(*BURST_MULTIPLIER)
            next_burst = burst_end + rng.expovariate(1 / burst_every)
        current = min(rate * (multiplier if t < burst_end else 1.0), max_rate)
        t += rng.expovariate(current)
        yield t


def replay_events(rows: list[dict], run_id: str) -> Iterator[dict]:
    """The replay rows as transaction events, looping forever."""
    steps = [r["step"] for r in rows]
    span_days = (max(steps) - min(steps)) // 24 + 1
    n, loop = 0, 0
    while True:
        shift = loop * span_days * 24
        for row in rows:
            txn = {k: v for k, v in row.items() if k != "actual_fraud"}
            txn["step"] += shift
            yield {"event_id": f"{run_id}-{n:09d}", "transaction": txn, "label": row["actual_fraud"]}
            n += 1
        loop += 1


def send_traffic(producer: Producer, topic: str, *, rate: float, burst_every: float = 30.0, max_rate: float = 200.0,
                 limit: int = 0, run_id: str | None = None, seed: int | None = None, replay_path: str | None = None,
                 report_every: float = 10.0, sleep=time.sleep, clock=time.monotonic) -> int:
    """Send ``limit`` transactions (0 = until stopped) and return how many were sent."""
    rows = load_replay(replay_path)
    if not rows:
        raise RuntimeError("no replay data; run scripts/build_demo_data.py")
    run_id = run_id or datetime.now(UTC).strftime("t%Y%m%d%H%M%S")
    start = last_report = clock()
    sent = sent_at_report = 0
    for event, due in zip(replay_events(rows, run_id), arrival_times(rate, burst_every=burst_every, max_rate=max_rate,
                                                                     seed=seed), strict=False):
        wait = start + due - clock()
        if wait > 0:
            if wait > 0.05:
                producer.flush()        # hand queued messages to the broker while there is time
            sleep(max(start + due - clock(), 0))
        event["sent_at"] = datetime.now(UTC).isoformat()
        producer.send(topic, encode(event), key=event["transaction"]["nameDest"].encode())
        sent += 1
        now = clock()
        if now - last_report >= report_every:
            rate_now = round((sent - sent_at_report) / (now - last_report), 1)
            logger.info("traffic", extra={"fields": {"sent": sent, "rate": rate_now, "run_id": run_id}})
            last_report, sent_at_report = now, sent
        if limit and sent >= limit:
            break
    producer.flush()
    return sent
