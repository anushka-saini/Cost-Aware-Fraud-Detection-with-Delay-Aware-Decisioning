"""Features for any dataset in the standard schema, built from the past only.

PaySim keeps its own models v1-v3 formulas (``fraud.features``); every other dataset
uses these. Which groups are built depends on the columns the adapter could
fill (see ``fraud.adapters.base.FEATURE_NEEDS``); the rest are switched off
and listed in the audit report.

"The past" means the rows before this one in time order (ties keep file
order). Every history feature of a row is computed from those rows only, so
appending later transactions never changes an earlier row's features. Stage
03 checks exactly that by rebuilding on a prefix of the data.

Groups:

* amount            amount, log_amount
* time_of_day       hour_sin, hour_cos, weekday_sin, weekday_cos
* type_one_hot      type_<value> for the types seen in the fit period
* <entity>_history  for the sender (card) and recipient (merchant):
                    n_before, n_<w>h (rows in the last w hours), amount_sum_<w>h,
                    avg_amount_before, amount_vs_avg (log ratio), hours_since_previous,
                    is_first (1 when the entity has no earlier row)
* pair_novelty      sender_new_recipient (first time this pair occurs),
                    sender_distinct_recipients_before
* shared_entities   shared_<column>_senders_before: how many different senders
                    (cards) earlier rows with the same value of <column> (a
                    device, an email domain, an address) came from
* balances          sender_balance_error, recipient_balance_error, recipient_balance_is_zero
* passthrough       numeric columns named in the config, as they are
* categorical       ``cat_<column>``: the column's frequency rank in the fit
                    period (0 = most common; unseen -1; missing -2)

Encoders (type list, categorical ranks) are fitted on the fit period only.
"""

from __future__ import annotations

import fnmatch

import numpy as np
import pandas as pd

from fraud.adapters.base import FEATURE_NEEDS

NO_PREVIOUS = -1.0
UNSEEN, MISSING = -1, -2
BINARY_PREFIXES = ("is_", "type_")


def _present(frame: pd.DataFrame, column: str) -> bool:
    return column in frame.columns and frame[column].notna().any()


def available_groups(frame: pd.DataFrame) -> dict:
    return {g: all(_present(frame, c) for c in needs) for g, needs in FEATURE_NEEDS.items()}


def _sanitise(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value))


def entity_history(ts: np.ndarray, amount: np.ndarray, ids: pd.Series, windows_hours, prefix: str) -> pd.DataFrame:
    """History features of each row's entity, from earlier rows only.

    Rows with a missing id get NaN (no entity to follow).
    """
    n = len(ts)
    codes, _ = pd.factorize(ids, sort=False)          # missing ids -> -1
    ts = np.asarray(ts, dtype=np.int64)
    amount = np.asarray(amount, dtype=np.float64)
    order = np.lexsort((np.arange(n), ts, codes))
    e, t, a = codes[order], ts[order], amount[order]

    new_group = np.r_[True, e[1:] != e[:-1]]
    start = np.maximum.accumulate(np.where(new_group, np.arange(n), 0))
    before = np.arange(n) - start

    prior_sum = pd.Series(a).groupby(e, sort=False).cumsum().to_numpy() - a
    avg_before = np.divide(prior_sum, before, out=np.zeros(n), where=before > 0)

    t0 = int(t.min()) if n else 0
    longest = max(windows_hours) * 3600 if windows_hours else 0
    span = int(t.max() - t0) + longest + 2 if n else 1
    key = (e.astype(np.int64) + 1) * span + (t - t0)      # sorted, and groups never overlap
    prefix_sum = np.r_[0.0, np.cumsum(a)]

    out = {f"{prefix}_n_before": before.astype(np.float64)}
    for w in windows_hours:
        lower = np.searchsorted(key, key - w * 3600, side="left")
        lower = np.maximum(lower, start)
        out[f"{prefix}_n_{w}h"] = (np.arange(n) - lower).astype(np.float64)
        out[f"{prefix}_amount_sum_{w}h"] = prefix_sum[np.arange(n)] - prefix_sum[lower]
    out[f"{prefix}_avg_amount_before"] = avg_before
    out[f"{prefix}_amount_vs_avg"] = np.where(before > 0, np.log1p(a) - np.log1p(avg_before), 0.0)
    previous_t = np.r_[t[0] if n else 0, t[:-1]]
    out[f"{prefix}_hours_since_previous"] = np.where(before > 0, (t - previous_t) / 3600.0, NO_PREVIOUS)
    out[f"is_{prefix}_first"] = (before == 0).astype(np.float64)

    result = np.empty((n, len(out)))
    for j, values in enumerate(out.values()):
        result[order, j] = values
    frame = pd.DataFrame(result, columns=list(out), index=ids.index)
    frame.loc[codes == -1, :] = np.nan
    return frame


def pair_novelty(ts: np.ndarray, senders: pd.Series, recipients: pd.Series) -> pd.DataFrame:
    n = len(ts)
    order = np.lexsort((np.arange(n), np.asarray(ts, dtype=np.int64)))
    pair = senders.astype("string").fillna("<na>") + "→" + recipients.astype("string").fillna("<na>")
    pair_sorted = pair.iloc[order].reset_index(drop=True)
    first_time = ~pair_sorted.duplicated()
    sender_sorted = senders.iloc[order].reset_index(drop=True)
    distinct_before = first_time.astype(np.int64).groupby(sender_sorted.astype("string").fillna("<na>")).cumsum() \
        - first_time.astype(np.int64)
    out = np.empty((n, 2))
    out[order, 0] = first_time.to_numpy(dtype=np.float64)
    out[order, 1] = distinct_before.to_numpy(dtype=np.float64)
    frame = pd.DataFrame(out, columns=["is_sender_new_recipient", "sender_distinct_recipients_before"],
                         index=senders.index)
    unknown = senders.isna().to_numpy() | recipients.isna().to_numpy()
    frame.loc[unknown, :] = np.nan
    return frame


def shared_entity_counts(ts: np.ndarray, senders: pd.Series, keys: pd.Series, name: str) -> pd.Series:
    """For each row, the number of different senders seen in earlier rows with the same key.

    Rows with a missing key get NaN. A sender seen before with this key counts
    once, including the row's own sender.
    """
    n = len(ts)
    order = np.lexsort((np.arange(n), np.asarray(ts, dtype=np.int64)))
    key_sorted = keys.iloc[order].astype("string").reset_index(drop=True)
    sender_sorted = senders.iloc[order].astype("string").fillna("<na>").reset_index(drop=True)
    first_pair = (~pd.DataFrame({"key": key_sorted, "sender": sender_sorted}).duplicated()).astype(np.int64)
    distinct_before = first_pair.groupby(key_sorted.fillna("<na>")).cumsum() - first_pair
    out = np.empty(n)
    out[order] = distinct_before.to_numpy(dtype=np.float64)
    out[keys.isna().to_numpy()] = np.nan
    return pd.Series(out, index=senders.index, name=f"shared_{_sanitise(name)}_senders_before")


def _expand(patterns, columns) -> list[str]:
    out = []
    for p in patterns or []:
        out += [c for c in columns if fnmatch.fnmatchcase(c, p) and c not in out]
    return out


def fit_encoders(standard: pd.DataFrame, fit_mask: np.ndarray, spec: dict) -> dict:
    fit = standard[fit_mask]
    groups = available_groups(standard)
    encoders = {"groups": groups}
    if groups["type_one_hot"] and spec.get("type_one_hot", True):
        counts = fit["type"].value_counts(dropna=True)
        encoders["types"] = [str(t) for t in counts.index]
    extras = [c for c in standard.columns if c not in FEATURE_NEEDS and c not in (
        "timestamp", "day", "type", "amount", "label", "sender_id", "recipient_id",
        "sender_balance_before", "sender_balance_after", "recipient_balance_before", "recipient_balance_after")]
    exclude = set(_expand(spec.get("passthrough_exclude"), extras))
    if spec.get("passthrough_auto"):
        # Every extra column: numeric ones as they are, the rest as categorical ranks.
        kept = [c for c in extras if c not in exclude]
        numeric = [c for c in kept if pd.api.types.is_numeric_dtype(standard[c])]
        categorical = [c for c in kept if c not in numeric]
    else:
        numeric = [c for c in _expand(spec.get("passthrough_numeric"), extras) if c not in exclude]
        categorical = [c for c in _expand(spec.get("passthrough_categorical"), extras) if c not in exclude]
    bad = [c for c in numeric if not pd.api.types.is_numeric_dtype(standard[c])]
    if bad:
        raise ValueError(f"passthrough_numeric columns are not numeric: {bad[:10]}")
    encoders["numeric"] = numeric
    encoders["categorical"] = {}
    for column in categorical:
        ranks = fit[column].astype("string").value_counts(dropna=True)
        encoders["categorical"][column] = {str(v): i for i, v in enumerate(ranks.index)}
    return encoders


def build_features(standard: pd.DataFrame, encoders: dict, spec: dict) -> pd.DataFrame:
    """Feature columns for every row of a standard-schema frame (index kept)."""
    groups = encoders["groups"]
    ts = standard["timestamp"].to_numpy(dtype=np.int64)
    amount = standard["amount"].to_numpy(dtype=np.float64)
    parts = [pd.DataFrame({"amount": amount, "log_amount": np.log1p(np.clip(amount, 0, None))}, index=standard.index)]

    if spec.get("time_of_day", True):
        hour = (ts // 3600) % 24
        weekday = (ts // 86400) % 7
        parts.append(pd.DataFrame({
            "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
            "weekday_sin": np.sin(2 * np.pi * weekday / 7), "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        }, index=standard.index))

    if "types" in encoders:
        parts.append(pd.DataFrame({f"type_{_sanitise(t)}": (standard["type"] == t).fillna(False).to_numpy(dtype=np.float64)
                                   for t in encoders["types"]}, index=standard.index))

    history = spec.get("history", {})
    for entity in ("sender", "recipient"):
        if groups.get(f"{entity}_history") and entity in history:
            parts.append(entity_history(ts, amount, standard[f"{entity}_id"], history[entity]["windows_hours"], entity))
    if groups.get("pair_novelty") and spec.get("pair_novelty", True):
        parts.append(pair_novelty(ts, standard["sender_id"], standard["recipient_id"]))
    for column in spec.get("shared_entities", {}).get("by", []):
        parts.append(shared_entity_counts(ts, standard["sender_id"], standard[column], column).to_frame())

    balance = {}
    if groups.get("sender_balance"):
        balance["sender_balance_error"] = (standard["sender_balance_before"] - standard["amount"]
                                           - standard["sender_balance_after"]).to_numpy(dtype=np.float64)
    if groups.get("recipient_balance"):
        balance["recipient_balance_error"] = (standard["recipient_balance_before"] + standard["amount"]
                                              - standard["recipient_balance_after"]).to_numpy(dtype=np.float64)
        balance["is_recipient_balance_zero"] = ((standard["recipient_balance_before"] == 0)
                                                & (standard["recipient_balance_after"] == 0)).to_numpy(dtype=np.float64)
    if balance:
        parts.append(pd.DataFrame(balance, index=standard.index))

    if encoders["numeric"]:
        parts.append(standard[encoders["numeric"]].astype("float32"))
    for column, ranks in encoders["categorical"].items():
        values = standard[column].astype("string")
        codes = values.map(ranks).astype("Float64").fillna(UNSEEN)
        codes = codes.where(values.notna(), MISSING)
        parts.append(pd.DataFrame({f"cat_{column}": codes.to_numpy(dtype=np.float32)}, index=standard.index))

    return pd.concat(parts, axis=1)


def feature_groups(columns) -> dict:
    """Which group each feature belongs to (for ablations and the report)."""
    out = {}
    for c in columns:
        if c in ("amount", "log_amount"):
            g = "amount"
        elif c.startswith("shared_"):
            g = "shared_entities"
        elif c.startswith(("hour_", "weekday_")):
            g = "time_of_day"
        elif c.startswith("type_"):
            g = "type"
        elif c.startswith(("sender_", "is_sender_")) and "balance" not in c:
            g = "pair_novelty" if c in ("is_sender_new_recipient", "sender_distinct_recipients_before") else "sender_history"
        elif c.startswith(("recipient_", "is_recipient_")) and "balance" not in c:
            g = "recipient_history"
        elif "balance" in c:
            g = "balances"
        elif c.startswith("cat_"):
            g = "categorical"
        else:
            g = "passthrough"
        out[c] = g
    return out
