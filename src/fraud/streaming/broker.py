"""Producers and consumers for a Kafka-compatible broker (Redpanda in
docker-compose), and an in-memory broker with the same commit behaviour for tests.

Consumers never commit on their own. A worker commits a batch's offsets only
after the batch's results are safely written, so a crash means the batch is
read again, never skipped.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol


class BrokerError(Exception):
    """The broker could not be reached or refused a write. Worth retrying."""


@dataclass(frozen=True)
class Message:
    topic: str
    partition: int
    offset: int
    key: bytes | None
    value: bytes | None


class Producer(Protocol):
    def send(self, topic: str, value: bytes, key: bytes | None = None) -> None: ...

    def flush(self) -> None:
        """Block until every message sent so far is acknowledged; raise BrokerError if any failed."""


class Consumer(Protocol):
    def poll(self, max_messages: int, timeout: float) -> list[Message]: ...

    def commit(self, messages: list[Message]) -> None: ...

    def close(self) -> None: ...


def _latest_offsets(messages: list[Message]) -> dict[tuple[str, int], int]:
    latest: dict[tuple[str, int], int] = {}
    for m in messages:
        latest[(m.topic, m.partition)] = max(latest.get((m.topic, m.partition), -1), m.offset)
    return latest


# ---------------------------------------------------------------------------
# Kafka / Redpanda
# ---------------------------------------------------------------------------

class KafkaProducer:
    def __init__(self, bootstrap_servers: str, client_id: str):
        from confluent_kafka import Producer as _Producer

        # Idempotent producer: a retried send is written once per partition.
        self._producer = _Producer({"bootstrap.servers": bootstrap_servers, "client.id": client_id,
                                    "enable.idempotence": True, "acks": "all", "linger.ms": 5})
        self._failures: list[str] = []

    def _delivered(self, error, message):
        if error is not None:
            self._failures.append(f"{message.topic()}: {error}")

    def send(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        while True:
            try:
                self._producer.produce(topic, value=value, key=key, on_delivery=self._delivered)
                break
            except BufferError:            # local queue full: wait for deliveries to drain
                self._producer.poll(0.1)
        self._producer.poll(0)

    def flush(self, timeout: float = 30) -> None:
        remaining = self._producer.flush(timeout)
        failures, self._failures = self._failures, []
        if remaining or failures:
            raise BrokerError(f"{remaining} messages not acknowledged; {len(failures)} failed: {failures[:3]}")


class KafkaConsumer:
    def __init__(self, bootstrap_servers: str, group_id: str, topics: list[str]):
        from confluent_kafka import Consumer as _Consumer

        self._consumer = _Consumer({"bootstrap.servers": bootstrap_servers, "group.id": group_id,
                                    "enable.auto.commit": False, "auto.offset.reset": "earliest"})
        self._consumer.subscribe(topics)

    def poll(self, max_messages: int, timeout: float) -> list[Message]:
        """Wait up to ``timeout`` for the first message, then take whatever else
        has already arrived, so a quiet stream adds no batching delay."""
        from confluent_kafka import KafkaError

        first = self._consumer.poll(timeout)
        if first is None:
            return []
        rest = self._consumer.consume(num_messages=max_messages - 1, timeout=0) if max_messages > 1 else []
        messages = []
        for m in [first, *rest]:
            if m.error():
                if m.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise BrokerError(str(m.error()))
            messages.append(Message(m.topic(), m.partition(), m.offset(), m.key(), m.value()))
        return messages

    def commit(self, messages: list[Message]) -> None:
        from confluent_kafka import KafkaException, TopicPartition

        offsets = [TopicPartition(t, p, o + 1) for (t, p), o in _latest_offsets(messages).items()]
        if offsets:
            try:
                self._consumer.commit(offsets=offsets, asynchronous=False)
            except KafkaException as error:
                raise BrokerError(str(error)) from error

    def close(self) -> None:
        self._consumer.close()


def ensure_topics(bootstrap_servers: str, topics: list[str], partitions: int) -> list[str]:
    """Create the topics that do not exist yet. Returns the ones created."""
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    try:
        existing = admin.list_topics(timeout=10).topics
    except KafkaException as error:
        raise BrokerError(str(error)) from error
    missing = [NewTopic(t, num_partitions=partitions, replication_factor=1) for t in topics if t not in existing]
    created = []
    for topic, future in (admin.create_topics(missing).items() if missing else []):
        try:
            future.result()
            created.append(topic)
        except KafkaException as error:
            if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise BrokerError(str(error)) from error
    return created


# ---------------------------------------------------------------------------
# In memory, for tests
# ---------------------------------------------------------------------------

class MemoryBroker:
    """Each topic is one partition held in a list; committed offsets are kept per consumer group."""

    def __init__(self):
        self.topics: dict[str, list[Message]] = defaultdict(list)
        self.committed: dict[tuple[str, str], int] = {}

    def append(self, topic: str, value: bytes | None, key: bytes | None = None) -> None:
        log = self.topics[topic]
        log.append(Message(topic, 0, len(log), key, value))

    def producer(self) -> "MemoryProducer":
        return MemoryProducer(self)

    def consumer(self, group_id: str, topics: list[str]) -> "MemoryConsumer":
        return MemoryConsumer(self, group_id, topics)

    def values(self, topic: str) -> list[dict]:
        return [json.loads(m.value) for m in self.topics[topic]]


class MemoryProducer:
    """Messages reach the topic only on flush, so an unflushed send is lost in a crash, as with Kafka."""

    def __init__(self, broker: MemoryBroker):
        self.broker, self.pending = broker, []

    def send(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        self.pending.append((topic, value, key))

    def flush(self) -> None:
        for topic, value, key in self.pending:
            self.broker.append(topic, value, key)
        self.pending = []


class MemoryConsumer:
    def __init__(self, broker: MemoryBroker, group_id: str, topics: list[str]):
        self.broker, self.group_id, self.topics = broker, group_id, topics
        self.position = {t: broker.committed.get((group_id, t), 0) for t in topics}

    def poll(self, max_messages: int, timeout: float = 0) -> list[Message]:
        messages = []
        for topic in self.topics:
            log = self.broker.topics[topic]
            take = log[self.position[topic]:self.position[topic] + max_messages - len(messages)]
            self.position[topic] += len(take)
            messages += take
        return messages

    def commit(self, messages: list[Message]) -> None:
        for (topic, _), offset in _latest_offsets(messages).items():
            self.broker.committed[(self.group_id, topic)] = offset + 1

    def close(self) -> None:
        pass
