"""Sparkov (Kaggle: kartik2112/fraud-detection). Simulated card transactions with
card numbers and merchants, January 2019 to December 2020.

The two files (fraudTrain.csv, fraudTest.csv) are one time series split at
21 June 2020; they are joined and re-split by the config's days. Cards and
merchants repeat, so the card-history and merchant-novelty features apply.
"""

import numpy as np
import pandas as pd

from fraud.adapters.base import Adapter

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


class SparkovAdapter(Adapter):
    name = "sparkov"
    description = "Sparkov simulated card transactions (1.85M rows, 2019-2020)"
    download = "kaggle datasets download -d kartik2112/fraud-detection -p data/raw/sparkov --unzip"
    licence = "CC0 (public domain), simulated data"

    def raw_files(self):
        return [self.config.resolve(p) for p in self.data["raw"]]

    def load_raw(self) -> pd.DataFrame:
        frames = [pd.read_csv(p, index_col=0) for p in self.raw_files()]
        return pd.concat(frames, ignore_index=True)

    def to_standard(self, raw: pd.DataFrame) -> pd.DataFrame:
        when = pd.to_datetime(raw["trans_date_trans_time"])
        start = when.min().normalize()
        seconds = ((when - start).dt.total_seconds()).astype("int64")
        birth = pd.to_datetime(raw["dob"])
        standard = pd.DataFrame({
            "timestamp": seconds,
            "day": (seconds // 86400).astype("int64"),
            "type": raw["category"].astype("string"),
            "amount": raw["amt"].astype("float64"),
            "sender_id": raw["cc_num"].astype("string"),
            "recipient_id": raw["merchant"].astype("string"),
            "label": raw["is_fraud"].astype("int64"),
            "customer_age_years": ((when - birth).dt.days / 365.25).astype("float64"),
            "distance_to_merchant_km": haversine_km(raw["lat"], raw["long"], raw["merch_lat"], raw["merch_long"]),
            "city_pop": raw["city_pop"].astype("float64"),
            "gender": raw["gender"].astype("string"),
            "state": raw["state"].astype("string"),
        })
        return standard
