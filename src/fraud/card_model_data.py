"""Data for IEEE-CIS model v2: v1's features plus the card feature groups, and the monthly folds.

v1's features come from stage 03's file, the new groups from
scripts/build_ieee_cis_card_features.py. Both files hold the labelled rows in
the same order (the build script checks this), so they are joined by position.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

V1_RUN = "models/runs/ieee_cis/lightgbm.joblib"
CARD_FEATURES = "data/processed/ieee_cis_card_features.parquet"
FEATURE_GROUPS = "models/runs/ieee_cis/v2/feature_groups.json"
RUNS = "models/runs/ieee_cis/v2"
BASE_COLUMNS = ["day", "label", "amount", "timestamp"]


def v1_features(config) -> list[str]:
    return list(joblib.load(config.resolve(V1_RUN))["features"])


def feature_groups(config) -> dict[str, list[str]]:
    group_of = json.loads(config.resolve(FEATURE_GROUPS).read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = {}
    for column, group in group_of.items():
        groups.setdefault(group, []).append(column)
    return groups


def load_frame(config, columns: list[str]) -> pd.DataFrame:
    """day, label, amount, timestamp and the named feature columns.

    Features are float32; the amount stays float64, since it is also the cost of a missed fraud.
    """
    v1_file = config.resolve(config["data"]["features"])
    card_file = config.resolve(CARD_FEATURES)
    v1_names = set(_parquet_columns(v1_file))
    from_v1 = [c for c in columns if c in v1_names and c not in BASE_COLUMNS]
    from_cards = [c for c in columns if c not in v1_names]
    frame = pd.read_parquet(v1_file, columns=BASE_COLUMNS + from_v1)
    if from_cards:
        cards = pd.read_parquet(card_file, columns=from_cards)
        if len(cards) != len(frame):
            raise ValueError("the card feature file does not have v1's rows")
        frame = pd.concat([frame, cards], axis=1)
    features = [c for c in columns if c not in BASE_COLUMNS]
    frame[features] = frame[features].astype("float32")
    return frame


def _parquet_columns(path) -> list[str]:
    return pq.ParquetFile(path).schema_arrow.names


def period_mask(day, period: dict) -> np.ndarray:
    low, high = period["range"]
    day = np.asarray(day)
    return (day >= low) & (day <= high)


def monthly_folds(config, day) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train rows, validation rows) for each of model_v2's monthly folds."""
    folds = config["model_v2"]["protocol"]["folds"]
    return [(period_mask(day, fold["train"]), period_mask(day, fold["validate"])) for fold in folds]


def runs_dir(config):
    path = config.resolve(RUNS)
    path.mkdir(parents=True, exist_ok=True)
    return path


class CardModel:
    """IEEE-CIS model v2's raw score: one family's seed average, or the rank blend of several.

    ``members`` maps a family to its seed models. With one member and weight 1
    the score is that family's seed average. With several, each family's seed
    average becomes its share of the reference (calibration-day) scores at or
    below it, and the shares are averaged with ``weights``.
    """

    def __init__(self, members: dict, features: list[str], weights: dict, references: dict | None = None):
        self.members = members
        self.features = features
        self.weights = weights
        self.references = references or {}

    def member_scores(self, X) -> dict:
        from fraud.models import predict_fraud_proba

        rows = X[self.features]
        scores = {}
        for family, models in self.members.items():
            by_seed = [predict_fraud_proba(model, rows) for model in models.values()]
            scores[family] = np.mean(by_seed, axis=0)
        return scores

    def raw_scores(self, X) -> np.ndarray:
        scores = self.member_scores(X)
        if len(self.weights) == 1:
            return scores[next(iter(self.weights))]
        total = np.zeros(len(X))
        for family, weight in self.weights.items():
            reference = self.references[family]
            share_at_or_below = np.searchsorted(reference, scores[family], side="right") / len(reference)
            total += weight * share_at_or_below
        return total


# Plain-English reasons, by the start of a feature's name. The first match wins.
REASONS = [
    ("card_matured", "the card had confirmed fraud at least 30 days ago"),
    ("linked_cards", "the card is linked to other cards through a shared device or email domain"),
    ("first_", "first time this card is seen with this device, email domain or product"),
    ("rows_before_", "how often this card, email domain or device has been seen before"),
    ("log_amount", "the amount"),
    ("amount_zscore", "the amount is unusual for this card"),
    ("amount_", "the amount's cents or decimals"),
    ("amount", "the amount"),
    ("sender_", "the card's recent activity"),
    ("shared_", "how many cards used this device, email domain or address before"),
    ("D", "the card's dates (how long since its first use, last use and similar)"),
    ("C", "Vesta's counts linked to the card (C columns)"),
    ("V", "Vesta's engineered signals (V columns)"),
    ("id_", "the device and browser details"),
    ("cat_", "a category such as the card type, email domain or device"),
    ("card", "the card's issuer and type codes"),
    ("addr", "the billing address codes"),
    ("dist", "the distance between addresses"),
]


def reason_for(feature: str) -> str:
    for prefix, text in REASONS:
        if feature.startswith(prefix):
            return text
    return f"the input {feature}"
