"""One place for every reported number.

``record`` merges a block into ``results/metrics.json`` together with the
script that produced it, so any figure in the dashboard or report can be
traced back to code.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fraud.config import get_settings
from fraud.registry import git_hash


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def metrics_path(dataset: str | None = None) -> Path:
    """``results/metrics.json`` (the models v1-v3 PaySim record) or ``results/<dataset>/metrics.json``.

    The pipeline's per-dataset files move with ``FRAUD_OUTPUT_ROOT`` (tests
    run the whole pipeline in a temporary folder); the models v1-v3 record never does.
    """
    if dataset is None:
        return get_settings().results / "metrics.json"
    from fraud.pipeline.config import output_root
    return output_root() / "results" / dataset / "metrics.json"


def load_metrics(dataset: str | None = None) -> dict:
    path = metrics_path(dataset)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def record(section: str, payload: dict, source: str, dataset: str | None = None) -> dict:
    """Replace ``section`` in the metrics file with ``payload`` and note its source.

    Without ``dataset`` this is the models v1-v3 record, results/metrics.json. The
    pipeline always passes a dataset, so it never writes that file.
    """
    path = metrics_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(dataset)
    metrics[section] = {
        "_source": source,
        "_generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "_git_hash": git_hash(),
        **_jsonable(payload),
    }
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics[section]
