"""Card features for IEEE-CIS model v2, each computable when the transaction arrives.

Rows must be in time order (ties keep file order). A feature of a row uses only
the rows before it and the row itself, never a later row, so the model could
compute it in production. Labels are used only once they are old enough: a
label counts from ``delay_days`` after its transaction.

Groups (see ``model_v2.feature_groups`` in configs/ieee_cis.yaml):

* card_behaviour    the amount against the card's earlier amounts (z-score),
                    and the D columns turned into dates (day - D)
* new_for_card      first time this card is seen with this device, email domain or product
* shared_entities   the size of the group of cards linked through shared
                    devices and email domains
* encodings         how many earlier rows had the same card, email domain,
                    device or browser; the email provider and suffix; the
                    operating system and browser with their versions
* amount_details    the cents part, and how many decimals the amount has
* matured_labels    whether the card had a fraud whose label was at least
                    ``delay_days`` old, and how much labelled history it has
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

UNSEEN = -1
MISSING = -2


def card_id(card1: pd.Series, addr1: pd.Series, day: pd.Series, d1: pd.Series) -> pd.Series:
    """card1 + addr1 + the card's first day (day - D1), as in IEEE-CIS model v1."""
    first_day = (day - d1).round().astype("Int64").astype("string").fillna("nan")
    parts = [card1.astype("string").fillna("nan"), addr1.astype("string").fillna("nan"), first_day]
    return parts[0].str.cat(parts[1:], sep="|")


def card_id_separation(card: pd.Series, label: pd.Series) -> dict:
    """How well the card ID separates cards: group sizes, and how often a card's rows share one label."""
    sizes = card.value_counts()
    repeated = sizes[sizes >= 2].index
    fraud_share = label.groupby(card).mean()
    repeated_share = fraud_share.loc[repeated]
    pure = (repeated_share == 0) | (repeated_share == 1)
    return {
        "n_rows": int(len(card)),
        "n_cards": int(len(sizes)),
        "rows_per_card_mean": float(sizes.mean()),
        "rows_per_card_median": float(sizes.median()),
        "rows_per_card_max": int(sizes.max()),
        "cards_with_two_or_more_rows": int(len(repeated)),
        "rows_on_cards_with_two_or_more_rows": int(sizes.loc[repeated].sum()),
        "share_of_repeated_cards_with_one_label": float(pure.mean()) if len(repeated) else None,
        "cards_with_any_fraud": int((fraud_share > 0).sum()),
    }


def amount_zscore_before(key: pd.Series, amount: pd.Series) -> pd.Series:
    """(amount - mean of the card's earlier amounts) / their standard deviation.

    Missing when the card has fewer than two earlier rows or they all have the same amount.
    """
    amount = amount.astype("float64")
    groups = amount.groupby(key, sort=False)
    n_before = groups.cumcount()
    sum_before = groups.cumsum() - amount
    squares_before = (amount ** 2).groupby(key, sort=False).cumsum() - amount ** 2
    mean_before = sum_before / n_before.where(n_before > 0)
    variance = squares_before / n_before.where(n_before > 0) - mean_before ** 2
    std_before = np.sqrt(variance.clip(lower=0))
    usable = (n_before >= 2) & (std_before > 1e-9)
    z = (amount - mean_before) / std_before
    return z.where(usable).astype("float32")


def days_minus(day: pd.Series, column: pd.Series) -> pd.Series:
    """day - D: a D column that counts days since some event, turned into the event's day."""
    return (day - column).astype("float32")


def first_use(key: pd.Series, entity: pd.Series) -> pd.Series:
    """1 the first time this card is seen with this value, 0 after; missing when the value is."""
    pair = key.astype("string") + "|" + entity.astype("string")
    first = (~pair.duplicated()).astype("float32")
    return first.where(entity.notna())


def count_before(values: pd.Series) -> pd.Series:
    """How many earlier rows had the same value; missing when the value is."""
    counts = values.groupby(values, sort=False).cumcount().astype("float32")
    return counts.where(values.notna())


class _Groups:
    """Union-find over cards and the values that link them, with each group's number of cards."""

    def __init__(self):
        self.parent: dict = {}
        self.size: dict = {}

    def find(self, item, cards: int = 0):
        """The group's root; a new item starts a group holding ``cards`` cards (1 for a card, 0 for a value)."""
        if item not in self.parent:
            self.parent[item] = item
            self.size[item] = cards
            return item
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def join(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.size[root_a] < self.size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]


def linked_cards(key: pd.Series, entities: dict[str, pd.Series], max_cards_per_value: int) -> pd.Series:
    """The number of cards in this card's group, after linking this row.

    Two cards are linked when they used the same value of one of ``entities``
    (a device, an email domain). Values already used by more than
    ``max_cards_per_value`` cards link nothing more, so a common value such as
    "Windows" does not join everyone into one group. Only this row and earlier
    rows are linked.
    """
    groups = _Groups()
    keys = key.to_numpy()
    columns = {name: series.to_numpy(dtype=object) for name, series in entities.items()}
    cards_per_value: dict = {}
    seen_pairs: set = set()
    out = np.empty(len(keys), dtype=np.float32)
    for i, card in enumerate(keys):
        card_node = ("card", card)
        groups.find(card_node, cards=1)
        for name, values in columns.items():
            value = values[i]
            if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
                continue
            value_node = (name, value)
            pair = (card, value_node)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                cards_per_value[value_node] = cards_per_value.get(value_node, 0) + 1
            if cards_per_value[value_node] <= max_cards_per_value:
                groups.join(card_node, value_node)
        out[i] = groups.size[groups.find(card_node)]
    return pd.Series(out, index=key.index)


def code_ranking(values: pd.Series, fit_rows: pd.Series) -> pd.Series:
    """Each value's code: its frequency rank on the fit rows (0 = most common)."""
    ranking = values[fit_rows].value_counts()
    return pd.Series(np.arange(len(ranking)), index=ranking.index)


def apply_codes(values: pd.Series, codes: pd.Series) -> pd.Series:
    """The values as codes from ``code_ranking``; unseen -1, missing -2."""
    coded = values.map(codes).astype("float32")
    coded = coded.where(values.isna() | coded.notna(), UNSEEN)
    return coded.where(values.notna(), MISSING).astype("float32")


def fitted_codes(values: pd.Series, fit_rows: pd.Series) -> pd.Series:
    """Integer codes by frequency on the fit rows (0 = most common); unseen -1, missing -2."""
    return apply_codes(values, code_ranking(values, fit_rows))


def email_parts(domain: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'gmail.com' -> ('gmail', 'com'); 'yahoo.co.uk' -> ('yahoo', 'uk')."""
    text = domain.astype("string")
    provider = text.str.split(".").str[0]
    suffix = text.str.split(".").str[-1]
    return provider, suffix


_VERSION = re.compile(r"(\d+)(?:[._](\d+))?")


def name_and_version(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'chrome 62.0' -> ('chrome', 62.0); 'Windows 10' -> ('windows', 10.0); 'Mac OS X 10_11_6' -> ('mac os x', 10.11)."""
    text = text.astype("string").str.lower()
    name = text.str.replace(r"[\d._]+.*$", "", regex=True).str.strip()
    parts = text.str.extract(_VERSION)
    major = pd.to_numeric(parts[0], errors="coerce")
    minor = pd.to_numeric(parts[1], errors="coerce")
    minor_digits = parts[1].str.len()
    version = major + (minor / 10.0 ** minor_digits).fillna(0)
    return name, version.astype("float32")


def device_brand(device_info: pd.Series) -> pd.Series:
    """The first word of DeviceInfo, lower case: 'SM-G892A Build/NRD90M' -> 'sm'."""
    return device_info.astype("string").str.lower().str.split(r"[\s\-_/]").str[0]


def amount_details(amount: pd.Series) -> pd.DataFrame:
    """The cents part, and how many decimals the amount has (amounts converted from another currency have three)."""
    amount = amount.astype("float64")
    cents = amount - np.floor(amount)
    thousandths = np.round(amount * 1000).astype("int64")
    whole = thousandths % 1000 == 0
    one_decimal = thousandths % 100 == 0
    two_decimals = thousandths % 10 == 0
    decimals = np.select([whole, one_decimal, two_decimals], [0, 1, 2], default=3)
    return pd.DataFrame({"amount_cents": cents.astype("float32"), "amount_decimals": decimals.astype("float32")},
                        index=amount.index)


def matured_labels(key: pd.Series, day: pd.Series, label: pd.Series, delay_days: int) -> pd.DataFrame:
    """The card's earlier rows whose labels are at least ``delay_days`` old.

    card_matured_rows: how many such rows; card_matured_frauds: how many of them were fraud.
    A row on day d counts rows of the same card on days up to d - delay_days.
    Rows without a label (missing, as in Kaggle's unlabelled test file) are not counted.
    """
    codes, _ = pd.factorize(key, sort=False)
    day_values = day.to_numpy(dtype=np.int64)
    labelled = label.notna().to_numpy()
    fraud = (label == 1).to_numpy()
    span = int(day_values.max()) + delay_days + 2
    composite = codes.astype(np.int64) * span + day_values
    cut_off = codes.astype(np.int64) * span + (day_values - delay_days)
    group_start = codes.astype(np.int64) * span

    def counted(mask):
        sorted_values = np.sort(composite[mask])
        upto = np.searchsorted(sorted_values, cut_off, side="right")
        start = np.searchsorted(sorted_values, group_start, side="left")
        return (upto - start).astype(np.float32)

    return pd.DataFrame({"card_matured_rows": counted(labelled),
                         "card_matured_frauds": counted(fraud)}, index=key.index)


def reduce_v_columns(frame: pd.DataFrame, columns: list[str], correlation_limit: float, sample_rows: int = 50_000,
                     seed: int = 0) -> dict:
    """Group V columns by their number of missing values, then keep in each group
    only columns whose |correlation| with every column kept before them is below the limit."""
    missing = frame[columns].isna().sum()
    groups: dict[int, list[str]] = {}
    for column in columns:
        groups.setdefault(int(missing[column]), []).append(column)
    sample = frame[columns].sample(min(sample_rows, len(frame)), random_state=seed)
    kept_by_group = {}
    for n_missing, members in sorted(groups.items()):
        correlations = sample[members].corr().abs().fillna(0)
        kept: list[str] = []
        for column in members:
            if all(correlations.loc[column, other] < correlation_limit for other in kept):
                kept.append(column)
        kept_by_group[str(n_missing)] = kept
    kept_all = [c for kept in kept_by_group.values() for c in kept]
    return {"n_columns": len(columns), "n_groups": len(groups), "n_kept": len(kept_all), "kept": kept_all,
            "kept_by_missing_count": kept_by_group}


def day_mask(day: pd.Series, period: dict) -> pd.Series:
    low, high = period["range"]
    return (day >= low) & (day <= high)


def build_groups(raw: pd.DataFrame, spec: dict, v_columns: list[str], rankings: dict | None = None):
    """Every group's columns, for the rows given (in time order).

    Text values become codes ranked on days 1-60; pass ``rankings`` from an
    earlier build to reuse its codes. Returns (features, group of each column, rankings).
    """
    day = (raw["TransactionDT"] // 86400).astype("int64")
    amount = raw["TransactionAmt"].astype("float64")
    label = raw["isFraud"]
    card = card_id(raw["card1"], raw["addr1"], day, raw["D1"])
    code_fit_rows = day_mask(day, spec["c_and_v"]["chosen_on"])
    columns: dict[str, pd.Series] = {}
    group_of: dict[str, str] = {}
    rankings = {} if rankings is None else rankings

    def coded(name: str, values: pd.Series) -> pd.Series:
        if name not in rankings:
            rankings[name] = code_ranking(values, code_fit_rows)
        return apply_codes(values, rankings[name])

    def add(group: str, name: str, values: pd.Series):
        columns[name] = values.astype("float32")
        group_of[name] = group

    c_columns = [c for c in raw.columns if c.startswith("C") and c[1:].isdigit()]
    for column in [*c_columns, *v_columns]:
        add("c_and_v", column, raw[column])

    add("card_behaviour", "amount_zscore_before", amount_zscore_before(card, amount))
    for column in spec["card_behaviour"]["d_columns_minus_day"]:
        add("card_behaviour", f"{column}_day", days_minus(day, raw[column]))

    for entity in spec["new_for_card"]["entities"]:
        add("new_for_card", f"first_{entity}_for_card", first_use(card, raw[entity]))

    shared = spec["shared_entities"]
    links = {name: raw[name] for name in shared["link_by"]}
    add("shared_entities", "linked_cards", linked_cards(card, links, shared["max_cards_per_value"]))

    sources = {"uid": card, **{name: raw[name] for name in spec["encodings"]["frequency_of"] if name != "uid"}}
    for name, values in sources.items():
        add("encodings", f"rows_before_{name}", count_before(values))
    for side in ("P", "R"):
        provider, suffix = email_parts(raw[f"{side}_emaildomain"])
        add("encodings", f"{side}_email_provider", coded(f"{side}_email_provider", provider))
        add("encodings", f"{side}_email_suffix", coded(f"{side}_email_suffix", suffix))
    os_name, os_version = name_and_version(raw["id_30"])
    browser, browser_version = name_and_version(raw["id_31"])
    add("encodings", "os_name", coded("os_name", os_name))
    add("encodings", "os_version", os_version)
    add("encodings", "browser_name", coded("browser_name", browser))
    add("encodings", "browser_version", browser_version)
    add("encodings", "device_brand", coded("device_brand", device_brand(raw["DeviceInfo"])))

    for name, values in amount_details(amount).items():
        add("amount_details", name, values)

    matured = matured_labels(card, day, label, spec["matured_labels"]["delay_days"])
    for name, values in matured.items():
        add("matured_labels", name, values)
    add("matured_labels", "card_matured_fraud_share", matured["card_matured_frauds"] / matured["card_matured_rows"].where(
        matured["card_matured_rows"] > 0))

    return pd.DataFrame(columns, index=raw.index), group_of, rankings
