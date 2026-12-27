"""Rerun a stage only when its inputs change.

A stage's fingerprint covers the config sections it reads, its own source
code, the files it reads (size and modification time for big data files)
and the metrics sections earlier stages wrote for it. ``fraud run`` skips a
stage whose fingerprint matches the last successful run, unless ``--force``.
The fingerprints live in ``models/runs/<ds>/stage_state.json`` (not in git).
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, datetime
from pathlib import Path


def _file_part(path: Path) -> str:
    if not path.exists():
        return f"{path}:missing"
    stat = path.stat()
    if stat.st_size < 5_000_000:
        return f"{path}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
    return f"{path}:{stat.st_size}:{int(stat.st_mtime)}"


def fingerprint(stage_module, config, sections: list[str], files: list[Path], upstream: dict) -> str:
    h = hashlib.sha256()
    h.update(inspect.getsource(stage_module).encode())
    h.update(config.hash(*sections).encode())
    for path in files:
        h.update(_file_part(path).encode())
    h.update(json.dumps(upstream, sort_keys=True, default=str).encode())
    return h.hexdigest()[:20]


class StageState:
    def __init__(self, runs_dir: Path):
        self.path = runs_dir / "stage_state.json"

    def _all(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def is_current(self, stage_id: str, value: str) -> bool:
        return self._all().get(stage_id, {}).get("fingerprint") == value

    def mark(self, stage_id: str, value: str, seconds: float):
        state = self._all()
        state[stage_id] = {"fingerprint": value, "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
                           "seconds": round(seconds, 1)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state, indent=2), encoding="utf-8")
