"""python -m fraud.streaming {topics,traffic,score,sink,measure}

The broker address and topic names come from the service settings
(FRAUD_KAFKA_BOOTSTRAP_SERVERS, FRAUD_TRANSACTIONS_TOPIC, ...).
"""

import argparse
import logging
import sys
import time

from fraud.service.middleware import JsonFormatter
from fraud.service.settings import get_service_settings
from fraud.streaming.broker import BrokerError, KafkaConsumer, KafkaProducer, ensure_topics

logger = logging.getLogger("fraud.streaming")


def _configure_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _create_topics(wait_seconds: float = 120) -> None:
    settings = get_service_settings()
    topics = [settings.transactions_topic, settings.decisions_topic, settings.transactions_dead_letter_topic,
              settings.decisions_dead_letter_topic]
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            created = ensure_topics(settings.kafka_bootstrap_servers, topics, settings.topic_partitions)
            logger.info("topics ready", extra={"fields": {"created": created, "partitions": settings.topic_partitions}})
            return
        except BrokerError as error:
            if time.monotonic() > deadline:
                raise
            logger.warning("broker not reachable yet", extra={"fields": {"error": str(error)[:200]}})
            time.sleep(3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fraud.streaming", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("topics", help="create the topics if they do not exist")
    traffic = commands.add_parser("traffic", help="replay held-out transactions into the transactions topic")
    traffic.add_argument("--rate", type=float, default=50.0, help="base transactions per second (default 50)")
    traffic.add_argument("--max-rate", type=float, default=200.0, help="cap during bursts (default 200)")
    traffic.add_argument("--burst-every", type=float, default=30.0,
                         help="average seconds between bursts; 0 for none (default 30)")
    traffic.add_argument("--limit", type=int, default=0, help="stop after this many (default: run until stopped)")
    traffic.add_argument("--seed", type=int, default=None)
    traffic.add_argument("--run-id", default=None, help="prefix of the event ids (default: the start time)")
    commands.add_parser("score", help="scoring worker: transactions -> decisions")
    commands.add_parser("sink", help="sink worker: decisions -> database")
    measure = commands.add_parser("measure", help="time send -> stored at several rates and print JSON")
    measure.add_argument("--seconds", type=float, default=60, help="length of each scenario (default 60)")
    measure.add_argument("--record", action="store_true",
                         help="also write the result to results/paysim/metrics.json, section streaming_latency")
    args = parser.parse_args(argv)

    _configure_logging()
    settings = get_service_settings()
    _create_topics()
    if args.command == "topics":
        return 0

    servers = settings.kafka_bootstrap_servers
    if args.command == "measure":
        import json

        from fraud.streaming.latency import measure

        result = measure(seconds=args.seconds)
        if args.record:
            from fraud.results import record

            record("streaming_latency", result, "python -m fraud.streaming measure --record (src/fraud/streaming/latency.py)",
                   dataset="paysim")
        print(json.dumps(result))
        return 0
    if args.command == "traffic":
        from fraud.streaming.traffic import send_traffic

        producer = KafkaProducer(servers, "traffic-generator")
        sent = send_traffic(producer, settings.transactions_topic, rate=args.rate, max_rate=args.max_rate,
                            burst_every=args.burst_every, limit=args.limit, run_id=args.run_id, seed=args.seed)
        logger.info("traffic finished", extra={"fields": {"sent": sent}})
        return 0

    options = {"batch_size": settings.stream_batch_size, "max_attempts": settings.stream_max_attempts}
    if args.command == "score":
        from fraud.service.core import get_scorer, warm_up
        from fraud.streaming.scoring import ScoringWorker

        warm_up(get_scorer())
        worker = ScoringWorker(KafkaConsumer(servers, settings.scoring_consumer_group, [settings.transactions_topic]),
                               KafkaProducer(servers, "scoring-worker"), decisions_topic=settings.decisions_topic,
                               dead_letter_topic=settings.transactions_dead_letter_topic, **options)
    else:
        from fraud.streaming.sink import SinkWorker

        worker = SinkWorker(KafkaConsumer(servers, settings.sink_consumer_group, [settings.decisions_topic]),
                            KafkaProducer(servers, "sink-worker"),
                            dead_letter_topic=settings.decisions_dead_letter_topic, **options)
    worker.stop_on_signals()
    logger.info("worker started", extra={"fields": {"worker": worker.name, "brokers": servers}})
    counts = worker.run(poll_timeout=settings.stream_poll_seconds)
    logger.info("worker stopped", extra={"fields": {"worker": worker.name, **counts}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
