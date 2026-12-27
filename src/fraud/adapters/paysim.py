"""PaySim (Kaggle: ealaxi/paysim1). Synthetic mobile-money transactions, one step = one hour."""

import pandas as pd

from fraud.adapters.base import Adapter
from fraud.data import RAW_DTYPES
from fraud.features import day_bucket


class PaySimAdapter(Adapter):
    name = "paysim"
    description = "PaySim mobile-money simulator: 6.36M transactions over 744 hourly steps"
    download = ("kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip   "
                "(then rename the CSV to data/raw/transaction_data.csv)")
    licence = "CC BY-SA 4.0"

    def load_raw(self) -> pd.DataFrame:
        return pd.read_csv(self.raw_files()[0], dtype=RAW_DTYPES)

    def to_standard(self, raw: pd.DataFrame) -> pd.DataFrame:
        hours = self.config["time"]["steps_per_day"]
        step = raw["step"].astype("int64")
        return pd.DataFrame({
            "timestamp": (step * 3600).astype("int64"),
            # The same day numbering as the feature table's day_bucket.
            "day": day_bucket(step, int(step.min())) if hours == 24 else (step - step.min()) // hours,
            "type": raw["type"].astype("string"),
            "amount": raw["amount"].astype("float64"),
            "sender_id": raw["nameOrig"].astype("string"),
            "recipient_id": raw["nameDest"].astype("string"),
            "sender_balance_before": raw["oldbalanceOrg"],
            "sender_balance_after": raw["newbalanceOrig"],
            "recipient_balance_before": raw["oldbalanceDest"],
            "recipient_balance_after": raw["newbalanceDest"],
            "label": raw["isFraud"].astype("int64"),
            "step": step,
            "isFlaggedFraud": raw["isFlaggedFraud"].astype("int64"),
        })
