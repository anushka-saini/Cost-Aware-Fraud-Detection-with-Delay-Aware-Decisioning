"""The loop both workers share: read a batch, handle it, commit its offsets.

Failures are sorted into three kinds:

* a message that can never be processed (bad JSON, a missing field) goes to
  the dead-letter topic with the reason, and the batch carries on;
* a temporary failure (database or broker unreachable) is retried with
  backoff; if it lasts, the worker exits without committing, and after the
  restart the batch is read again;
* any other error retries the batch one message at a time, so a single bad
  message ends up in the dead-letter topic instead of blocking the partition.
"""

import logging
import signal
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError

from fraud.streaming.broker import BrokerError, Consumer, Message, Producer
from fraud.streaming.events import InvalidMessage, encode

logger = logging.getLogger("fraud.streaming")
TEMPORARY = (OperationalError, BrokerError, IntegrityError)


def is_temporary(error: Exception) -> bool:
    if isinstance(error, TEMPORARY):
        return True
    return isinstance(error, DBAPIError) and error.connection_invalidated


class Worker:
    name = "worker"

    def __init__(self, consumer: Consumer, producer: Producer, dead_letter_topic: str, *, batch_size: int = 200,
                 max_attempts: int = 3, retry_delay: float = 0.5):
        self.consumer, self.producer = consumer, producer
        self.dead_letter_topic = dead_letter_topic
        self.batch_size, self.max_attempts, self.retry_delay = batch_size, max_attempts, retry_delay
        self.stop_event = threading.Event()
        self.counts = {"messages": 0, "batches": 0, "dead_letters": 0, "retries": 0}

    def parse(self, value: bytes | None):
        """Turn a message into an event; raise InvalidMessage if it never can be."""
        raise NotImplementedError

    def handle(self, items: list[tuple[Message, object]]) -> None:
        """Process parsed events and send their output. Raising retries the whole call."""
        raise NotImplementedError

    # -- running -----------------------------------------------------------

    def run(self, *, idle_exit_seconds: float | None = None, poll_timeout: float = 1.0) -> dict:
        """Run until stopped (SIGTERM, SIGINT or ``stop()``) or, with
        ``idle_exit_seconds``, until no message arrived for that long."""
        last_message = time.monotonic()
        while not self.stop_event.is_set():
            messages = self.consumer.poll(self.batch_size, poll_timeout)
            if not messages:
                if idle_exit_seconds is not None and time.monotonic() - last_message >= idle_exit_seconds:
                    break
                continue
            last_message = time.monotonic()
            self.process(messages)
            self.consumer.commit(messages)
            self.counts["messages"] += len(messages)
            self.counts["batches"] += 1
        self.consumer.close()
        return self.counts

    def stop(self, *_):
        self.stop_event.set()

    def stop_on_signals(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)

    def process(self, messages: list[Message]) -> None:
        items = []
        for message in messages:
            try:
                items.append((message, self.parse(message.value)))
            except InvalidMessage as error:
                self.dead_letter(message, "invalid", str(error))
        if not items:
            return
        try:
            self._with_retries(lambda: self.handle(items))
        except Exception as error:
            if is_temporary(error):
                raise
            if len(items) == 1:
                self.dead_letter(items[0][0], "failed", repr(error))
                return
            logger.warning("batch failed; retrying one message at a time",
                           extra={"fields": {"worker": self.name, "error": repr(error), "messages": len(items)}})
            for item in items:
                try:
                    self._with_retries(lambda item=item: self.handle([item]))
                except Exception as one_error:
                    if is_temporary(one_error):
                        raise
                    self.dead_letter(item[0], "failed", repr(one_error))

    def _with_retries(self, action: Callable[[], None]) -> None:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return action()
            except Exception as error:
                if attempt == self.max_attempts:
                    raise
                self.counts["retries"] += 1
                logger.warning("retrying", extra={"fields": {"worker": self.name, "attempt": attempt, "error": repr(error)}})
                time.sleep(self.retry_delay * 2 ** (attempt - 1))

    def dead_letter(self, message: Message, reason: str, detail: str) -> None:
        payload = {"reason": reason, "detail": detail[:2000], "worker": self.name, "source_topic": message.topic,
                   "partition": message.partition, "offset": message.offset,
                   "key": message.key.decode(errors="replace") if message.key else None,
                   "value": (message.value or b"").decode(errors="replace")[:10_000],
                   "failed_at": datetime.now(UTC).isoformat()}
        self.producer.send(self.dead_letter_topic, encode(payload), key=message.key)
        self.producer.flush()
        self.counts["dead_letters"] += 1
        logger.warning("message sent to the dead-letter topic",
                       extra={"fields": {"worker": self.name, "reason": reason, "detail": detail[:300],
                                         "topic": message.topic, "offset": message.offset}})
