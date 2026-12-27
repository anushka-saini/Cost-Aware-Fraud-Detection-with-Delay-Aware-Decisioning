"""Any labelled CSV, given a column mapping in the config.

    data:
      adapter: csv
      raw: data/raw/my_transactions.csv
    adapter:
      columns:                 # standard name -> column in the file
        timestamp: event_time
        amount: value
        label: is_fraud
        sender_id: card_id     # optional ones may be left out
      timestamp_format: datetime   # datetime | seconds | hours

Columns not mapped are kept as extras (for passthrough features).
"""

import pandas as pd

from fraud.adapters.base import STANDARD, Adapter


class CSVMappingAdapter(Adapter):
    name = "csv"
    description = "a labelled CSV with a column mapping"
    download = "(your own file: put it at the path in data.raw)"

    def load_raw(self) -> pd.DataFrame:
        return pd.read_csv(self.raw_files()[0])

    def to_standard(self, raw: pd.DataFrame) -> pd.DataFrame:
        spec = self.config["adapter"]
        mapping = {k: v for k, v in spec["columns"].items() if k in STANDARD and k != "day"}
        unknown = [v for v in mapping.values() if v not in raw.columns]
        if unknown:
            raise ValueError(f"mapped columns not in the file: {unknown}")
        out = pd.DataFrame({std: raw[col] for std, col in mapping.items()})
        unit = spec.get("timestamp_format", "seconds")
        if unit == "datetime":
            # Seconds since midnight of the first day, so days start at midnight.
            when = pd.to_datetime(out["timestamp"])
            out["timestamp"] = ((when - when.min().normalize()).dt.total_seconds()).astype("int64")
        else:
            seconds = out["timestamp"].astype("int64") * (3600 if unit == "hours" else 1)
            # Numeric times count from the first transaction unless an offset is given.
            out["timestamp"] = seconds - int(seconds.min()) + int(spec.get("timestamp_offset", 0))
        out["day"] = (out["timestamp"] // 86400).astype("int64")
        out["amount"] = out["amount"].astype("float64")
        out["label"] = out["label"].astype("int64")
        for c in ("type", "sender_id", "recipient_id"):
            if c in out:
                out[c] = out[c].astype("string")
        extras = raw.drop(columns=list(mapping.values()))
        return pd.concat([out, extras], axis=1)
