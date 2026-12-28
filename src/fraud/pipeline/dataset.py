"""The feature table a stage works on, for any dataset.

PaySim uses its models v1-v3 feature table (``fraud.data``); other datasets use the
table stage 03 writes to ``data/processed/<ds>_features.parquet``. Rows are
in time order and limited to the days the config's periods cover.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd

from fraud.pipeline.config import PERIODS, DatasetConfig, output_root
from fraud.results import _jsonable


def processed_path(config: DatasetConfig):
    return config.resolve(config["data"]["features"])


def features_file(config: DatasetConfig):
    return output_root() / "results" / config.name / "features.json"


def feature_columns(config: DatasetConfig) -> list[str]:
    """The model inputs. PaySim: the named models v1-v3 feature set. Others: what stage 03 built."""
    spec = config["features"]
    if spec["builder"] == "paysim":
        from fraud.features import FEATURE_SETS
        return list(FEATURE_SETS[spec["set"]])
    path = features_file(config)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: run stage 03 first")
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def save_feature_list(config: DatasetConfig, payload: dict):
    path = features_file(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def load_frame(config: DatasetConfig, columns: Sequence[str] | None = None, periods: Sequence[str] = PERIODS) -> pd.DataFrame:
    """Rows of the given periods with the requested columns plus day, label and amount."""
    day, label, amount = config.day_column, config.label_column, config.amount_column
    days = config.days_of(periods)
    if config["features"]["builder"] == "paysim":
        from fraud.data import load_feature_frame
        wanted = list(dict.fromkeys([*(columns or []), "step", day, label, amount]))
        frame = load_feature_frame(wanted if columns is not None else None)
    else:
        path = processed_path(config)
        if not path.exists():
            raise RuntimeError(f"{path} is missing: run stage 03 first")
        wanted = None if columns is None else list(dict.fromkeys([*columns, day, label, amount, "timestamp"]))
        frame = pd.read_parquet(path, columns=wanted)
    return frame[frame[day].isin(days)]


def period_mask(frame: pd.DataFrame, config: DatasetConfig, period: str) -> np.ndarray:
    return frame[config.day_column].isin(config.days(period)).to_numpy()


def xy(frame: pd.DataFrame, config: DatasetConfig, days, features):
    rows = frame[frame[config.day_column].isin(list(days))]
    return rows[list(features)], rows[config.label_column].to_numpy()
