"""Demo replay for the live feed: WS /ops/stream.

Reads the held-out replay rows in time order, scores each one exactly as
POST /ops/score would, stores it, and pushes the result to the browser. Cases
created along the way appear in the review queue. This is the live feed
where no broker runs (the public demo); with Docker the feed shows the
streaming pipeline's decisions instead (routers/streamed_decisions.py).
"""

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select

from fraud.service.core import assessment_response, score_raw
from fraud.service.db import SessionLocal, Transaction
from fraud.service.replay import load_replay
from fraud.service.security import ROLES, user_from_token
from fraud.service.settings import get_service_settings

router = APIRouter()
BUSY = "The live replay is busy with other visitors. Try again in a minute."

# Replays running in this worker. The event loop runs one coroutine at a time,
# so a plain counter is enough.
_open_streams = 0


def _score_one(row: dict) -> dict:
    txn = {k: v for k, v in row.items() if k != "actual_fraud"}
    with SessionLocal() as db:
        assessment = score_raw(db, txn, source="stream", true_label=row["actual_fraud"], actor="stream-replay")
        return {
            **assessment_response(assessment),
            "transaction_id": assessment.transaction_id,
            "amount": txn["amount"],
            "type": txn["type"],
            "step": txn["step"],
            "name_orig": txn["nameOrig"],
            "name_dest": txn["nameDest"],
            "actual_fraud": row["actual_fraud"],
            "created_at": assessment.created_at.isoformat(),
        }


def _already_streamed() -> int:
    with SessionLocal() as db:
        return db.scalar(select(func.count()).select_from(Transaction).where(Transaction.source == "stream")) or 0


@router.websocket("/ops/stream")
async def stream(websocket: WebSocket, token: str = "", speed: float = 5.0, limit: int = 0, restart: bool = False):
    """Query parameters: ``token`` (JWT), ``speed`` (transactions per second,
    0.2 up to FRAUD_REPLAY_MAX_SPEED, 200 by default), ``limit`` (stop after
    this many; 0 = all), ``restart`` (replay from the first row even if some
    were already streamed)."""
    global _open_streams
    await websocket.accept()
    try:
        with SessionLocal() as db:
            user = user_from_token(token, db)
        if user.role not in ROLES:
            raise ValueError("role")
    except Exception:
        await websocket.close(code=4401, reason="Not authenticated")
        return

    rows = load_replay()
    if not rows:
        await websocket.send_json({"event": "error", "detail": "No replay data. Run scripts/build_demo_data.py"})
        await websocket.close()
        return
    settings = get_service_settings()
    if settings.replay_max_streams and _open_streams >= settings.replay_max_streams:
        await websocket.send_json({"event": "error", "detail": BUSY})
        await websocket.close()
        return
    _open_streams += 1
    try:
        offset = 0 if restart else (await run_in_threadpool(_already_streamed)) % len(rows)
        speed = min(max(speed, 0.2), settings.replay_max_speed)
        await websocket.send_json({"event": "start", "total": len(rows), "offset": offset, "speed": speed})
        sent = 0
        for row in rows[offset:]:
            if limit and sent >= limit:
                break
            result = await run_in_threadpool(_score_one, row)
            await websocket.send_json({"event": "transaction", "position": offset + sent + 1, **result})
            sent += 1
            await asyncio.sleep(1.0 / speed)
        await websocket.send_json({"event": "end", "sent": sent})
        await websocket.close()
    except WebSocketDisconnect:
        return
    finally:
        _open_streams -= 1
