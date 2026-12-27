"""Dataset configuration: ``configs/<dataset>.yaml``.

One file per dataset holds every number the analysis uses: paths, column
names, split days, costs, seeds, search spaces, the final-test rule. Stage
code reads them from here; it contains no dataset-specific numbers itself.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from fraud.config import PROJECT_ROOT

CONFIG_DIR = PROJECT_ROOT / "configs"
PERIODS = ("train", "tune", "calibrate", "test")
REQUIRED = ("name", "mode", "data", "columns", "periods", "costs", "seeds", "statistics", "features",
            "models", "decisions", "final_test")
MODES = ("frozen", "research")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    raw: dict = field(repr=False)
    path: Path | None = None

    # --- access ------------------------------------------------------------

    def __getitem__(self, key):
        return self.raw[key]

    def get(self, key, default=None):
        return self.raw.get(key, default)

    def section(self, key) -> dict:
        return copy.deepcopy(self.raw.get(key) or {})

    @property
    def mode(self) -> str:
        return self.raw["mode"]

    @property
    def frozen(self) -> bool:
        return self.mode == "frozen"

    @property
    def title(self) -> str:
        return self.raw.get("title", self.name)

    # --- columns -----------------------------------------------------------

    @property
    def day_column(self) -> str:
        return self.raw["columns"]["day"]

    @property
    def label_column(self) -> str:
        return self.raw["columns"]["label"]

    @property
    def amount_column(self) -> str:
        return self.raw["columns"]["amount"]

    # --- periods -----------------------------------------------------------

    def days(self, period: str) -> list[int]:
        if period not in self.raw["periods"]:
            raise ConfigError(f"{self.name}: unknown period {period!r}")
        return list(self.raw["periods"][period])

    def days_of(self, periods) -> list[int]:
        out = []
        for period in periods:
            out += self.days(period)
        return out

    @property
    def all_days(self) -> list[int]:
        return self.days_of(PERIODS)

    @property
    def check_days(self) -> list[int]:
        """Days inside the calibration period used as its out-of-sample check
        (``check_days`` list, or a single ``check_day``; default: its last day)."""
        if self.raw.get("check_days"):
            return [int(d) for d in self.raw["check_days"]]
        return [int(self.raw.get("check_day", self.days("calibrate")[-1]))]

    @property
    def check_day(self) -> int:
        """The first check day (PaySim has exactly one: day 13)."""
        return self.check_days[0]

    @property
    def folds(self) -> list[tuple[list[int], list[int]]]:
        return [(list(f["train"]), list(f["validate"])) for f in self.raw.get("folds", [])]

    def legacy_name(self, period: str) -> str:
        return (self.raw.get("legacy_period_names") or {}).get(period, period)

    # --- numbers -----------------------------------------------------------

    @property
    def cost_false_block(self) -> float:
        return float(self.raw["costs"]["false_block"])

    @property
    def cost_review(self) -> float:
        return float(self.raw["costs"]["review"])

    @property
    def n_bootstrap(self) -> int:
        return int(self.raw["statistics"]["n_bootstrap"])

    @property
    def bootstrap_seed(self) -> int:
        return int(self.raw["statistics"]["bootstrap_seed"])

    @property
    def significance(self) -> float:
        return float(self.raw["statistics"]["significance"])

    @property
    def final_seeds(self) -> list[int]:
        return list(self.raw["seeds"]["final"])

    @property
    def selection_seeds(self) -> list[int]:
        return list(self.raw["seeds"].get("selection", self.raw["seeds"]["final"][:3]))

    @property
    def search_seed(self) -> int:
        return int(self.raw["seeds"].get("search", self.final_seeds[0]))

    def hash(self, *sections: str) -> str:
        """Stable hash of the given top-level sections (all of them when none are given)."""
        part = {k: self.raw.get(k) for k in sections} if sections else self.raw
        return hashlib.sha256(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else PROJECT_ROOT / path


def validate(raw: dict, source: str = "config") -> None:
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ConfigError(f"{source}: missing sections {missing}")
    if raw["mode"] not in MODES:
        raise ConfigError(f"{source}: mode must be one of {MODES}, not {raw['mode']!r}")
    periods = raw["periods"]
    absent = [p for p in PERIODS if p not in periods]
    if absent:
        raise ConfigError(f"{source}: periods {absent} are not defined")
    ordered = [d for p in PERIODS for d in periods[p]]
    if ordered != sorted(ordered) or len(set(ordered)) != len(ordered):
        raise ConfigError(f"{source}: periods must be in time order and must not overlap: {periods}")
    for i, fold in enumerate(raw.get("folds", [])):
        inside = set(periods["train"]) | set(periods["tune"])
        if not set(fold["train"]) | set(fold["validate"]) <= inside:
            raise ConfigError(f"{source}: fold {i} uses days outside train + tune")
        if max(fold["train"]) >= min(fold["validate"]):
            raise ConfigError(f"{source}: fold {i} validates on days before its training days end")
    if raw["costs"].get("missed_fraud") != "amount":
        raise ConfigError(f"{source}: costs.missed_fraud must be 'amount' (the only cost model implemented)")
    if raw.get("protocol_status", "approved") not in ("proposed", "approved"):
        raise ConfigError(f"{source}: protocol_status must be 'proposed' or 'approved'")
    if raw["mode"] == "frozen" and "frozen" not in raw:
        raise ConfigError(f"{source}: frozen mode needs a 'frozen' block naming the saved runs")
    check = raw.get("check_days") or ([raw["check_day"]] if raw.get("check_day") is not None else [])
    if check and not set(check) < set(periods["calibrate"]):
        raise ConfigError(f"{source}: check days must be some (not all) of the calibration days")


def display_path(path: str | Path) -> str:
    """A path for reports: relative to the repository when inside it."""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def output_root() -> Path:
    """Where results/, reports/ and models/runs/ of the pipeline go: the
    repository, or ``FRAUD_OUTPUT_ROOT`` (read at call time) for tests."""
    root = os.environ.get("FRAUD_OUTPUT_ROOT")
    return Path(root) if root else PROJECT_ROOT


def _expand_days(value):
    """``{range: [a, b]}`` (inclusive) or a list of days -> a list of days."""
    if isinstance(value, dict) and "range" in value:
        low, high = value["range"]
        return list(range(int(low), int(high) + 1))
    return value


def normalise(raw: dict) -> dict:
    raw = dict(raw)
    raw["periods"] = {k: _expand_days(v) for k, v in raw.get("periods", {}).items()}
    raw["folds"] = [{k: _expand_days(v) for k, v in fold.items()} for fold in raw.get("folds", [])]
    if raw.get("check_days") is not None:
        raw["check_days"] = _expand_days(raw["check_days"])
    return raw


def available() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


@lru_cache
def load_config(name: str) -> DatasetConfig:
    path = Path(name)
    if path.suffix not in (".yaml", ".yml"):
        path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise ConfigError(f"No config for dataset {name!r} at {path}. Available: {available()}")
    raw = normalise(yaml.safe_load(path.read_text(encoding="utf-8")))
    validate(raw, str(path))
    return DatasetConfig(name=raw["name"], raw=raw, path=path)
