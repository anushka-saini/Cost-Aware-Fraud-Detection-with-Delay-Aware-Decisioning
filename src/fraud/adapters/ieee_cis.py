"""IEEE-CIS Fraud Detection (Kaggle competition ``ieee-fraud-detection``).

Real e-commerce card transactions from Vesta. Only ``train_transaction.csv``
(and ``train_identity.csv``, joined on TransactionID) carry labels; the
competition's test files do not, so the final test period is carved from the
end of the labelled data (see configs/ieee_cis.yaml).

What the data has and lacks, compared with the standard schema:

* ``TransactionDT`` is a time offset in seconds from an undisclosed reference,
  so ``day = TransactionDT // 86400`` (the first day is day 1).
* There is no account or card number. ``sender_id`` is a *card proxy* built
  from the card and address columns named in the config. Two real cards can
  share a proxy and one card can have several; the audit reports this. With
  ``sender_first_day_from: D1`` the proxy also gets the card's first day,
  ``day - D1`` (D1 counts the days since the card's first transaction), which
  separates cards that share the other columns.
* There is no recipient or merchant id and there are no balances, so the
  recipient-history, pair-novelty and balance features are switched off.

Licence: the competition data may be used for non-commercial purposes only
and may not be redistributed. Its rows must not go into the repository, a
Docker image or a public demo.
"""

import re

import pandas as pd

from fraud.adapters.base import Adapter

# Vesta's numeric columns (counts, time deltas, distances, the engineered V
# columns, card and address codes), read as float32 to halve their memory: the
# labelled file is 590,540 rows by 394 columns. TransactionAmt is not among
# them, because the amount is the cost of a missed fraud and stays exact.
SINGLE_PRECISION = re.compile(r"^(C\d+|D\d+|V\d+|dist\d|card[235]|addr[12])$")


def _single_precision_dtypes(path) -> dict:
    header = pd.read_csv(path, nrows=0).columns
    return {column: "float32" for column in header if SINGLE_PRECISION.match(column)}


def _downcast_decimals(frame: pd.DataFrame) -> pd.DataFrame:
    decimals = frame.select_dtypes("float64").columns
    return frame.astype(dict.fromkeys(decimals, "float32"))


class IEEECISAdapter(Adapter):
    name = "ieee_cis"
    description = "IEEE-CIS / Vesta e-commerce transactions (labelled part: 590,540 rows)"
    download = ("Accept the rules at https://www.kaggle.com/competitions/ieee-fraud-detection/rules, then:\n"
                "    pip install kaggle\n"
                "    kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee_cis\n"
                "    (unzip ieee-fraud-detection.zip inside data/raw/ieee_cis)")
    licence = "Kaggle competition rules: non-commercial use only, no redistribution"

    def raw_files(self):
        return [self.config.resolve(self.data["raw"]["transactions"]), self.config.resolve(self.data["raw"]["identity"])]

    def load_raw(self) -> pd.DataFrame:
        transactions, identity = self.raw_files()
        frame = pd.read_csv(transactions, dtype=_single_precision_dtypes(transactions))
        # The identity file is small (26 MB); its decimal columns are id_01 to id_38's numeric ones.
        ident = _downcast_decimals(pd.read_csv(identity))
        # The identity file names some columns id-01 in one release and id_01 in another.
        ident.columns = [c.replace("-", "_") for c in ident.columns]
        return frame.merge(ident, on="TransactionID", how="left", validate="one_to_one")

    def to_standard(self, raw: pd.DataFrame) -> pd.DataFrame:
        mapping = self.config["adapter"]
        day = (raw["TransactionDT"] // 86400).astype("int64")
        parts = [raw[c].astype("string").fillna("nan") for c in mapping["sender_id_from"]]
        first_day_from = mapping.get("sender_first_day_from")
        if first_day_from:
            first_day = (day - raw[first_day_from]).round()
            parts.append(first_day.astype("Int64").astype("string").fillna("nan"))
        sender = parts[0].str.cat(parts[1:], sep="|")
        standard = pd.DataFrame({
            "timestamp": raw["TransactionDT"].astype("int64"),
            "day": day,
            "type": raw["ProductCD"].astype("string"),
            "amount": raw["TransactionAmt"].astype("float64"),
            "sender_id": sender,
            "label": raw["isFraud"].astype("int64"),
            "transaction_id": raw["TransactionID"].astype("int64"),
        })
        extras = raw.drop(columns=["TransactionDT", "TransactionAmt", "isFraud", "TransactionID"])
        return pd.concat([standard, extras], axis=1)
