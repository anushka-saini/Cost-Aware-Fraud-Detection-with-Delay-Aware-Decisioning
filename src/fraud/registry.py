"""Versioned model bundles.

A bundle is everything needed to serve or re-evaluate a model: the fitted
model, the exact feature list, the calibrator, the thresholds, the metrics it
was promoted on and where it came from. Stored as
``<model_dir>/registry/<name>/<version>/bundle.joblib`` with a readable
``meta.json`` next to it. Models for a dataset other than PaySim live one
level down, ``<name>/<dataset>/<version>``; PaySim's models v1-v3 bundles stay at
``<name>/<version>``, where the API has always loaded them.
"""

import json
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path

import joblib
import lightgbm
import sklearn

from fraud.config import get_settings


def _registry_root() -> Path:
    return get_settings().models / "registry"


def git_hash() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=get_settings().project_root,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def library_versions() -> dict:
    # Read torch's version from its package metadata, so saving a bundle does not import it.
    return {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__, "torch": package_version("torch")}


def _model_root(name: str, dataset: str | None = None) -> Path:
    return _registry_root() / name if dataset is None else _registry_root() / name / dataset


def list_versions(name: str, dataset: str | None = None) -> list[str]:
    root = _model_root(name, dataset)
    if not root.is_dir():
        return []
    return sorted((p.name for p in root.iterdir() if (p / "bundle.joblib").is_file()),
                  key=lambda v: int(v.lstrip("v")))


def list_datasets(name: str) -> list[str]:
    """Datasets with their own models under ``name`` (PaySim's are at the top level)."""
    root = _registry_root() / name
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not (p / "bundle.joblib").is_file()
                  and any((q / "bundle.joblib").is_file() for q in p.iterdir() if q.is_dir()))


def save_bundle(name: str, *, model, feature_columns, calibrator=None, thresholds=None, metrics=None,
                train_days=None, protocol=None, extra=None, dataset: str | None = None) -> Path:
    """Write a new version of ``name`` (for ``dataset``) and return its directory."""
    versions = list_versions(name, dataset)
    version = f"v{int(versions[-1].lstrip('v')) + 1 if versions else 1}"
    target = _model_root(name, dataset) / version
    target.mkdir(parents=True, exist_ok=False)
    meta = {
        "name": name, "version": version, **({"dataset": dataset} if dataset else {}),
        "model_class": type(model).__name__,
        "feature_columns": list(feature_columns),
        "calibration": getattr(calibrator, "method", None),
        "thresholds": thresholds, "metrics": metrics,
        "train_days": list(train_days) if train_days is not None else None,
        "protocol": protocol,
        "git_hash": git_hash(), "versions": library_versions(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    joblib.dump({"model": model, "calibrator": calibrator, **meta}, target / "bundle.joblib")
    readable = {k: v for k, v in meta.items() if k not in ("autoencoder", "reference_row")}
    (target / "meta.json").write_text(json.dumps(readable, indent=2, default=str), encoding="utf-8")
    return target


def load_bundle(name: str, version: str | None = None, dataset: str | None = None) -> dict:
    """Load a version of ``name`` (the latest when ``version`` is None)."""
    versions = list_versions(name, dataset)
    where = name if dataset is None else f"{name}/{dataset}"
    if not versions:
        raise FileNotFoundError(f"No registered model named {where!r} under {_registry_root()}")
    version = version or versions[-1]
    if version not in versions:
        raise FileNotFoundError(f"{where} has no version {version}; available: {versions}")
    return joblib.load(_model_root(name, dataset) / version / "bundle.joblib")
