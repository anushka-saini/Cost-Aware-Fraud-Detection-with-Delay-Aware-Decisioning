"""Dataset adapters: each one maps a raw dataset to the standard transaction schema.

Standard columns (an adapter fills the ones its data has):

=========================  =============================================
timestamp                  seconds since the dataset's own start
day                        whole days since the start (the split unit)
type                       transaction type / product (string)
amount                     transaction amount (also the cost of a missed fraud)
sender_id                  paying account or card
recipient_id               receiving account or merchant
sender_balance_before      sender's balance before / after the transaction
sender_balance_after
recipient_balance_before   recipient's balance before / after
recipient_balance_after
label                      1 = fraud, 0 = legitimate
=========================  =============================================

Everything else in the raw data is kept as extra columns. Features that need
a missing standard column are switched off and listed in the audit report.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = ["timestamp", "day", "amount", "label"]
OPTIONAL = ["type", "sender_id", "recipient_id", "sender_balance_before", "sender_balance_after",
            "recipient_balance_before", "recipient_balance_after"]
STANDARD = REQUIRED + OPTIONAL

# Which feature groups need which standard columns.
FEATURE_NEEDS = {
    "time_of_day": ["timestamp"],
    "type_one_hot": ["type"],
    "sender_history": ["sender_id", "timestamp"],
    "recipient_history": ["recipient_id", "timestamp"],
    "pair_novelty": ["sender_id", "recipient_id"],
    "sender_balance": ["sender_balance_before", "sender_balance_after"],
    "recipient_balance": ["recipient_balance_before", "recipient_balance_after"],
}


class DataMissing(FileNotFoundError):
    """The raw files are not on disk. The message says how to download them."""


class Adapter:
    name = "base"
    description = ""
    download = ""          # the exact command(s) to fetch the data
    licence = ""

    def __init__(self, config):
        self.config = config
        self.data = config["data"]

    # --- files -------------------------------------------------------------

    def raw_files(self) -> list[Path]:
        raw = self.data["raw"]
        files = raw if isinstance(raw, list) else [raw]
        return [self.config.resolve(f) for f in files]

    def check_available(self):
        missing = [str(p) for p in self.raw_files() if not p.exists()]
        if missing:
            raise DataMissing(
                f"{self.config.name}: raw data not found: {missing}.\n"
                f"Download it with:\n    {self.download}\n"
                "Nothing is invented in its place: the pipeline stops here.")

    # --- loading -----------------------------------------------------------

    def load_raw(self) -> pd.DataFrame:
        raise NotImplementedError

    def to_standard(self, raw: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def load_standard(self) -> pd.DataFrame:
        """The whole dataset in the standard schema, in time order (ties keep file order)."""
        self.check_available()
        frame = self.to_standard(self.load_raw())
        missing = [c for c in REQUIRED if c not in frame.columns]
        if missing:
            raise ValueError(f"{self.name} adapter did not produce {missing}")
        if not frame["timestamp"].is_monotonic_increasing:
            frame = frame.sort_values("timestamp", kind="stable")
        return frame.reset_index(drop=True)

    @staticmethod
    def capabilities(frame: pd.DataFrame) -> dict:
        present = [c for c in STANDARD if c in frame.columns and frame[c].notna().any()]
        groups = {group: all(c in present for c in needs) for group, needs in FEATURE_NEEDS.items()}
        return {"present": present, "absent": [c for c in STANDARD if c not in present], "feature_groups": groups}
