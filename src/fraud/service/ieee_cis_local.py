"""IEEE-CIS model v2 on this computer: the replay of days 152-182, its review queue, cases and simulator scores.

Kaggle's competition rules do not allow sharing the IEEE-CIS data or anything
built from its rows, so none of this runs in the public demo: the router
refuses in demo mode, and the replay's state is kept in a SQLite file under
models/runs/ieee_cis/v2/ (ignored by git and Docker), never in the service's
own database.

The data, the registered model fraud_scorer/ieee_cis/v2 and its calibrator are
loaded on the first request (about half a minute) and kept in memory. Each
replayed transaction is scored on its own, through the registered model.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from fraud.card_model_data import load_frame, period_mask, reason_for, runs_dir
from fraud.pipeline.config import load_config

REGISTRY = ("fraud_scorer", "v2", "ieee_cis")
TIERS = ("approve", "review", "block")
ACTIONS = ("approve", "decline", "escalate")
LICENCE_NOTE = ("IEEE-CIS replay and scoring run only on a computer with the data. Kaggle's competition rules "
                "do not allow sharing the data or anything built from its rows, so the public demo shows "
                "summary results only.")
LABEL_DELAY_DAYS = 30


@dataclass
class Loaded:
    rows: pd.DataFrame          # days 152-182: position, transaction_id, day, timestamp, amount, product, label, card
    X: pd.DataFrame             # the model's inputs for those rows
    history: pd.DataFrame       # every labelled row: transaction_id, day, timestamp, amount, product, label, card
    similar_pool: pd.DataFrame  # days 122-151 with v2's calibrated probability, for "similar past cases"
    model: object
    calibrator: object
    thresholds: dict
    explainer: object           # the LightGBM member's first seed, for SHAP values
    features: list[str]
    version: str


def missing_files(config) -> list[str]:
    from fraud.registry import list_versions

    paths = [config["data"]["features"], "data/processed/ieee_cis_card_features.parquet",
             config["data"]["raw"]["transactions"], "models/runs/ieee_cis/v2/calibration_scores.npz"]
    missing = [p for p in paths if not config.resolve(p).exists()]
    try:
        if REGISTRY[1] not in list_versions(REGISTRY[0], REGISTRY[2]):
            missing.append("models/registry/fraud_scorer/ieee_cis/v2")
    except FileNotFoundError:
        missing.append("models/registry/fraud_scorer/ieee_cis/v2")
    return missing


def _card_key(frame: pd.DataFrame) -> pd.Series:
    # card1 + addr1 + the card's first day, as in models v1 and v2.
    first_day = frame["D1_day"].round().astype("Int64").astype("string").fillna("nan")
    parts = [frame["card1"].astype("Int64").astype("string").fillna("nan"),
             frame["addr1"].astype("Int64").astype("string").fillna("nan"), first_day]
    return parts[0].str.cat(parts[1:], sep="|")


def _load(config) -> Loaded:
    from fraud.registry import load_bundle

    v2 = config["model_v2"]
    bundle = load_bundle(REGISTRY[0], REGISTRY[1], REGISTRY[2])
    features = list(bundle["feature_columns"])
    frame = load_frame(config, list(dict.fromkeys([*features, "card1", "addr1", "D1_day"])))
    extra = pd.read_parquet(config.resolve(config["data"]["features"]), columns=["group_type"])
    ids = pd.read_csv(config.resolve(config["data"]["raw"]["transactions"]), usecols=["TransactionID", "isFraud"])
    if not np.array_equal(ids["isFraud"].to_numpy(), frame["label"].to_numpy()):
        raise RuntimeError("the raw IEEE-CIS rows do not line up with the feature file")

    history = pd.DataFrame({
        "transaction_id": ids["TransactionID"].to_numpy(), "day": frame["day"].to_numpy(),
        "timestamp": frame["timestamp"].to_numpy(), "amount": frame["amount"].to_numpy(),
        "product": extra["group_type"].astype("string").to_numpy(), "label": frame["label"].to_numpy(),
        "card": _card_key(frame).to_numpy(),
    })
    test = period_mask(frame["day"], v2["protocol"]["test"])
    rows = history.loc[test].reset_index(drop=True)
    rows.insert(0, "position", np.arange(len(rows)))
    X = frame.loc[test, features].reset_index(drop=True)

    calibration = np.load(runs_dir(config) / "calibration_scores.npz")
    pool = history.loc[period_mask(frame["day"], v2["protocol"]["calibrate"])].reset_index(drop=True)
    if not np.array_equal(pool["label"].to_numpy(), calibration["y"]):
        raise RuntimeError("the saved calibration-day scores do not line up with the feature file")
    pool["fraud_probability"] = bundle["calibrator"].transform(calibration["blend"])

    model = bundle["model"]
    explainer = next(iter(model.members["lightgbm"].values()))
    return Loaded(rows=rows, X=X, history=history, similar_pool=pool, model=model, calibrator=bundle["calibrator"],
                  thresholds=dict(bundle["thresholds"]), explainer=explainer, features=features,
                  version=f"{REGISTRY[2]}/{REGISTRY[1]}")


class Store:
    """The replay's progress and the analysts' decisions, in a local SQLite file."""

    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS replayed (
                position INTEGER PRIMARY KEY, transaction_id INTEGER NOT NULL, fraud_probability REAL NOT NULL,
                tier TEXT NOT NULL, actual_fraud INTEGER NOT NULL, scored_at TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id INTEGER NOT NULL, action TEXT NOT NULL,
                note TEXT NOT NULL, actor TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL)""")

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def next_position(self) -> int:
        with self._connect() as db:
            value = db.execute("SELECT MAX(position) FROM replayed").fetchone()[0]
        return 0 if value is None else value + 1

    def add(self, events: list[dict]):
        with self._connect() as db:
            db.executemany("INSERT INTO replayed VALUES (:position, :transaction_id, :fraud_probability, :tier, "
                           ":actual_fraud, :scored_at)", events)

    def replayed(self, after: int = -1, limit: int = 200) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM replayed WHERE position > ? ORDER BY position DESC LIMIT ?",
                              (after, limit)).fetchall()
        return [dict(r) for r in rows]

    def counts(self) -> dict:
        with self._connect() as db:
            row = db.execute("""SELECT COUNT(*) AS n, SUM(actual_fraud) AS fraud,
                SUM(tier = 'approve') AS approve, SUM(tier = 'review') AS review, SUM(tier = 'block') AS block,
                SUM(actual_fraud = 1 AND tier != 'approve') AS caught,
                SUM(actual_fraud = 1 AND tier = 'approve') AS missed,
                SUM(actual_fraud = 0 AND tier = 'block') AS wrongful_blocks FROM replayed""").fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}

    def open_reviews(self, limit: int) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("""SELECT r.* FROM replayed r WHERE r.tier = 'review' AND NOT EXISTS
                (SELECT 1 FROM decisions d WHERE d.transaction_id = r.transaction_id AND d.action != 'escalate')
                ORDER BY r.fraud_probability DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def replayed_row(self, transaction_id: int) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM replayed WHERE transaction_id = ?", (transaction_id,)).fetchone()
        return dict(row) if row else None

    def decisions(self, transaction_id: int) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM decisions WHERE transaction_id = ? ORDER BY id",
                              (transaction_id,)).fetchall()
        return [dict(r) for r in rows]

    def decide(self, transaction_id: int, action: str, note: str, actor: str, role: str):
        with self._connect() as db:
            db.execute("INSERT INTO decisions (transaction_id, action, note, actor, role, created_at) "
                       "VALUES (?, ?, ?, ?, ?, ?)", (transaction_id, action, note, actor, role, _now()))

    def reset(self):
        with self._connect() as db:
            db.execute("DELETE FROM replayed")
            db.execute("DELETE FROM decisions")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class LocalIeeeCis:
    def __init__(self):
        self.config = load_config("ieee_cis")
        self._lock = threading.Lock()
        self._loaded: Loaded | None = None
        self.store = Store(runs_dir(self.config) / "local_replay.sqlite")

    @property
    def loaded(self) -> Loaded:
        with self._lock:
            if self._loaded is None:
                self._loaded = _load(self.config)
            return self._loaded

    def tier(self, probability: float) -> str:
        t = self.loaded.thresholds
        if probability >= t["t_block"]:
            return "block"
        return "review" if probability >= t["t_review"] else "approve"

    def score(self, position: int) -> tuple[float, float]:
        data = self.loaded
        row = data.X.iloc[[position]]
        raw = float(data.model.raw_scores(row)[0])
        return raw, float(data.calibrator.transform(np.array([raw]))[0])

    def replay(self, count: int) -> list[dict]:
        """Scores the next ``count`` transactions one at a time, stores them and returns them in order."""
        data = self.loaded
        start = self.store.next_position()
        events = []
        for position in range(start, min(start + count, len(data.rows))):
            row = data.rows.iloc[position]
            _, probability = self.score(position)
            events.append({"position": position, "transaction_id": int(row["transaction_id"]),
                           "fraud_probability": probability, "tier": self.tier(probability),
                           "actual_fraud": int(row["label"]), "scored_at": _now()})
        self.store.add(events)
        return [self.describe(e) for e in events]

    def describe(self, event: dict) -> dict:
        row = self.loaded.rows.iloc[event["position"]]
        return {**event, "day": int(row["day"]), "amount": float(row["amount"]), "product": str(row["product"]),
                "card": str(row["card"])}

    def status(self) -> dict:
        data = self.loaded
        v2 = self.config["model_v2"]
        return {"available": True, "model": data.version, "thresholds": data.thresholds,
                "review_cap": v2["main_review_cap"], "days": v2["protocol"]["test"]["range"],
                "n_rows": int(len(data.rows)), "n_fraud": int(data.rows["label"].sum()),
                "replayed": self.store.counts()}

    def explanation(self, position: int) -> dict:
        data = self.loaded
        features = data.model.features
        row = data.X.iloc[[position]][features]
        contributions = data.explainer.predict(row, pred_contrib=True)[0]
        values = row.iloc[0]
        shown = [{"feature": f, "label": reason_for(f), "shap_value": float(c),
                  "feature_value": None if pd.isna(values[f]) else float(values[f])}
                 for f, c in zip(features, contributions[:-1], strict=True) if c != 0]
        return {"base_value": float(contributions[-1]), "units": "log-odds",
                "model": "LightGBM member of the blend, first seed (TreeSHAP)", "contributions": shown}

    def card_history(self, row: pd.Series, limit: int = 15) -> list[dict]:
        history = self.loaded.history
        earlier = history[(history["card"] == row["card"]) & (history["timestamp"] < row["timestamp"])]
        out = []
        for _, h in earlier.tail(limit).iloc[::-1].iterrows():
            matured = row["day"] - h["day"] >= LABEL_DELAY_DAYS
            out.append({"transaction_id": int(h["transaction_id"]), "day": int(h["day"]), "amount": float(h["amount"]),
                        "product": str(h["product"]),
                        "label": ("fraud" if h["label"] == 1 else "legitimate") if matured else "not known yet"})
        return out

    def similar_cases(self, row: pd.Series, probability: float, limit: int = 5) -> list[dict]:
        pool = self.loaded.similar_pool
        same = pool[(pool["product"] == row["product"]) & pool["amount"].between(row["amount"] / 2, row["amount"] * 2)]
        nearest = same.iloc[np.argsort(np.abs(same["fraud_probability"].to_numpy() - probability))[:limit]]
        return [{"transaction_id": int(r["transaction_id"]), "day": int(r["day"]), "amount": float(r["amount"]),
                 "fraud_probability": float(r["fraud_probability"]), "label": "fraud" if r["label"] == 1 else "legitimate"}
                for _, r in nearest.iterrows()]

    def case(self, transaction_id: int) -> dict | None:
        event = self.store.replayed_row(transaction_id)
        if event is None:
            return None
        row = self.loaded.rows.iloc[event["position"]]
        return {**self.describe(event), "thresholds": self.loaded.thresholds, "model": self.loaded.version,
                "explanation": self.explanation(event["position"]),
                "card_history": self.card_history(row),
                "similar_cases": self.similar_cases(row, event["fraud_probability"]),
                "decisions": self.store.decisions(transaction_id)}

    def queue(self, limit: int = 200) -> list[dict]:
        return [self.describe(e) for e in self.store.open_reviews(limit)]

    def simulator(self) -> dict:
        """v2's calibrated probabilities on days 152-182 with their labels and amounts, for the threshold simulator."""
        saved = np.load(runs_dir(self.config) / "test_days.npz")
        v2 = self.config["model_v2"]
        return {"days": v2["protocol"]["test"]["range"], "model": self.loaded.version,
                "thresholds": self.loaded.thresholds, "review_cap": v2["main_review_cap"], "costs": v2["costs"],
                "probability": saved["v2_probs"].astype(float).tolist(), "label": saved["y"].astype(int).tolist(),
                "amount": saved["amount"].astype(float).tolist()}


_instance: LocalIeeeCis | None = None
_instance_lock = threading.Lock()


def local() -> LocalIeeeCis:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = LocalIeeeCis()
        return _instance
