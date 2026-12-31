"""Unit tests for the pipeline pieces: configs, the reproduction
comparator, the rule engine, the dataset adapters and the past-only
features. None of them needs data on disk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud.pipeline.config import ConfigError, load_config, normalise, validate


def test_every_config_loads():
    from fraud.pipeline.config import available
    names = available()
    assert {"paysim", "ieee_cis", "sparkov"} <= set(names)
    for name in names:
        config = load_config(name)
        assert config.name == name
        days = config.all_days
        assert days == sorted(days)


def test_paysim_config_is_the_recorded_protocol():
    from fraud import tuning
    from fraud.data import DENSE_DAYS, SPLITS, TARGET
    config = load_config("paysim")
    assert config.frozen
    assert SPLITS == {"train": [5, 6, 7], "eval_1": [8, 9, 10], "eval_2": [11, 12, 13], "held_out": [14, 15, 16]}
    assert {config.legacy_name(p): config.days(p) for p in ("train", "tune", "calibrate", "test")} == SPLITS
    assert DENSE_DAYS == (5, 16) and TARGET == "isFraud"
    assert config.folds == [([5, 6, 7], [8, 9, 10]), ([5, 6, 7, 8], [9, 10])] == [tuple(f) for f in tuning.FOLDS]
    assert config.check_days == [13]
    assert (config.cost_false_block, config.cost_review, config.n_bootstrap, config.bootstrap_seed) == (5.0, 1.0, 200, 42)
    assert config.final_seeds == [42, 1, 2, 3, 4]
    assert config["decisions"]["odds_margin"] == 2.0 and config["decisions"]["margin_points"] == 9


def test_research_protocols_have_the_expected_status():
    # IEEE-CIS was approved after its audit; Sparkov has not been reviewed.
    assert load_config("ieee_cis")["protocol_status"] == "approved"
    assert load_config("sparkov")["protocol_status"] == "proposed"
    for name in ("ieee_cis", "sparkov"):
        assert load_config(name).mode == "research"


def minimal(**changes):
    raw = {"name": "x", "mode": "research", "data": {}, "columns": {"day": "day", "label": "label", "amount": "amount"},
           "periods": {"train": {"range": [0, 3]}, "tune": [4], "calibrate": [5, 6], "test": [7]},
           "costs": {"missed_fraud": "amount", "false_block": 5, "review": 1},
           "seeds": {"final": [42]}, "statistics": {"n_bootstrap": 10, "bootstrap_seed": 1, "significance": 0.05},
           "features": {}, "models": {}, "decisions": {}, "final_test": {}}
    raw.update(changes)
    return normalise(raw)


def test_validation_rejects_bad_protocols():
    validate(minimal())
    with pytest.raises(ConfigError, match="time order"):
        validate(minimal(periods={"train": [0, 1], "tune": [1], "calibrate": [2], "test": [3]}))
    with pytest.raises(ConfigError, match="check days"):
        validate(minimal(check_days=[7]))
    with pytest.raises(ConfigError, match="fold"):
        validate(minimal(folds=[{"train": [0, 1], "validate": [7]}]))
    with pytest.raises(ConfigError, match="missed_fraud"):
        validate(minimal(costs={"missed_fraud": 100, "false_block": 5, "review": 1}))
    assert minimal()["periods"]["train"] == [0, 1, 2, 3]


def test_compare_tolerance_aliases_and_strings():
    from fraud.pipeline.reproduce import compare
    recorded = {"v3": {"pr_auc": 0.5, "n": 3, "tier": "BLOCK"}, "note": "words only", "_source": "x"}
    same = {"challenger": {"pr_auc": 0.5 + 5e-7, "n": 3, "tier": "BLOCK"}}
    result = compare(recorded, same, aliases={"v3": "challenger"})
    assert result["passed"] and result["numbers"] == 2 and result["strings"] == 1 and result["exact"] == 1
    assert not compare(recorded, {"challenger": {"pr_auc": 0.5 + 2e-6, "n": 3, "tier": "BLOCK"}},
                       aliases={"v3": "challenger"})["passed"]
    assert not compare(recorded, {"challenger": {"pr_auc": 0.5, "n": 3, "tier": "REVIEW"}},
                       aliases={"v3": "challenger"})["passed"]
    missing = compare(recorded, {"challenger": {"pr_auc": 0.5}}, aliases={"v3": "challenger"})
    assert not missing["passed"] and missing["n_missing"] == 2


def test_compare_counts_numbers_hidden_in_prose():
    from fraud.pipeline.reproduce import compare
    # A prose key is skipped only when its value holds no numeric value.
    assert compare({"note": {"text": "x", "n": 12}}, {"note": {"text": "x", "n": 13}})["passed"] is False
    assert compare({"note": "plain"}, {"note": "different"})["passed"] is True
    assert compare({"verdict": "BLOCK"}, {"verdict": "REVIEW"})["passed"] is True     # prose, by design


def test_rules_tiers_and_cut_off_search():
    from fraud.rules import RuleSet
    rng = np.random.default_rng(0)
    n = 4000
    amount = rng.lognormal(4, 1, n)
    label = (amount > np.quantile(amount, 0.97)) & (rng.random(n) < 0.6)
    frame = pd.DataFrame({"amount": amount, "label": label.astype(int), "flag": (rng.random(n) < 0.01).astype(int)})
    frame.loc[frame["flag"] == 1, "label"] = 1
    spec = {"definitions": [
        {"key": "flag", "label": "Flag", "description": "flag set", "when": "flag == 1"},
        {"key": "big", "label": "Big", "description": "large", "when": "amount >= {cut_off}",
         "cut_off_search": {"among": "amount > 0", "column": "amount", "percentiles": [50, 100], "decimals": 2,
                            "tier": "REVIEW", "objective": "self"}}],
        "engine": {"key": "both", "label": "Both", "description": "highest", "combine": ["flag", "big"]}}
    rules = RuleSet(spec, cost_false_block=5.0, cost_review=1.0, label_column="label", amount_column="amount")
    plan = rules.design(frame)
    assert plan["tiers"]["flag"] == "BLOCK"              # every hit is fraud
    assert plan["tiers"]["big"] == "REVIEW"
    cut = plan["cut_offs"]["big"]
    assert np.quantile(amount, 0.5) <= cut <= amount.max()
    tiers = rules.apply(frame, plan, "both")
    assert set(np.unique(tiers)) <= {0, 1, 2}
    assert (tiers[frame["flag"].to_numpy() == 1] == 2).all()


class FakeConfig(dict):
    def __init__(self, raw):
        super().__init__(raw)
        self.raw = raw

    def resolve(self, path):
        from pathlib import Path
        return Path(path)


def test_paysim_adapter_matches_feature_day_buckets():
    from fraud.adapters.paysim import PaySimAdapter
    from fraud.features import day_bucket
    raw = pd.DataFrame({"step": [1, 23, 24, 25, 100], "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
                        "amount": [1.0, 2.0, 3.0, 4.0, 5.0], "nameOrig": list("abcde"), "nameDest": list("fghij"),
                        "oldbalanceOrg": [10.0] * 5, "newbalanceOrig": [9.0] * 5, "oldbalanceDest": [0.0] * 5,
                        "newbalanceDest": [1.0] * 5, "isFraud": [0, 1, 0, 0, 1], "isFlaggedFraud": [0] * 5})
    adapter = PaySimAdapter(FakeConfig({"data": {"raw": "x.csv"}, "time": {"steps_per_day": 24}}))
    out = adapter.to_standard(raw)
    assert out["timestamp"].tolist() == [s * 3600 for s in raw["step"]]
    assert out["day"].tolist() == day_bucket(raw["step"], raw["step"].min()).tolist()
    assert out["sender_balance_before"].tolist() == raw["oldbalanceOrg"].tolist()
    assert out["label"].tolist() == raw["isFraud"].tolist()


def test_ieee_adapter_card_proxy_and_days():
    from fraud.adapters.ieee_cis import IEEECISAdapter
    raw = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [86400, 86400 * 2 + 5, 86400 * 3 - 1],
                        "TransactionAmt": [10.0, 20.5, 30.0], "isFraud": [0, 1, 0], "ProductCD": ["W", "C", "W"],
                        "card1": [100, 100, 200], "card2": [1.0, 1.0, np.nan], "addr1": [5.0, 5.0, 6.0],
                        "V1": [0.1, 0.2, 0.3], "M4": ["M0", None, "M2"]})
    adapter = IEEECISAdapter(FakeConfig({"data": {"raw": {"transactions": "t", "identity": "i"}},
                                         "adapter": {"sender_id_from": ["card1", "card2", "addr1"]}}))
    out = adapter.to_standard(raw)
    assert out["day"].tolist() == [1, 2, 2]
    assert out["sender_id"].iloc[0] == out["sender_id"].iloc[1] != out["sender_id"].iloc[2]
    assert "nan" in out["sender_id"].iloc[2]
    assert "recipient_id" not in out and "sender_balance_before" not in out
    assert {"V1", "M4", "card1"} <= set(out.columns)
    from fraud.adapters.base import Adapter
    caps = Adapter.capabilities(out)["feature_groups"]
    assert caps["sender_history"] and not caps["recipient_history"] and not caps["sender_balance"]


def test_ieee_card_proxy_can_include_the_cards_first_day():
    from fraud.adapters.ieee_cis import IEEECISAdapter
    # Rows 1 and 2 are one card (first day 1); row 3 shares card1 and addr1 but started on day 2.
    raw = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [86400, 86400 * 3, 86400 * 3],
                        "TransactionAmt": [10.0, 20.0, 30.0], "isFraud": [0, 0, 1], "ProductCD": ["W", "W", "W"],
                        "card1": [100, 100, 100], "addr1": [5.0, 5.0, 5.0], "D1": [0.0, 2.0, 1.0]})
    adapter = IEEECISAdapter(FakeConfig({"data": {"raw": {"transactions": "t", "identity": "i"}},
                                         "adapter": {"sender_id_from": ["card1", "addr1"], "sender_first_day_from": "D1"}}))
    senders = adapter.to_standard(raw)["sender_id"]
    assert senders.iloc[0] == senders.iloc[1] != senders.iloc[2]
    assert senders.iloc[0].endswith("|1") and senders.iloc[2].endswith("|2")


def test_shared_entity_counts_use_earlier_rows_only():
    from fraud.generic_features import shared_entity_counts
    ts = np.array([1, 2, 3, 4, 5, 6])
    senders = pd.Series(["a", "b", "a", "c", "b", "d"])
    devices = pd.Series(["x", "x", "x", None, "x", "y"])
    counts = shared_entity_counts(ts, senders, devices, "DeviceInfo")
    assert counts.name == "shared_DeviceInfo_senders_before"
    assert counts.iloc[[0, 1, 2, 4, 5]].tolist() == [0.0, 1.0, 2.0, 2.0, 0.0]
    assert np.isnan(counts.iloc[3])
    # Adding later rows never changes an earlier row.
    prefix = shared_entity_counts(ts[:3], senders[:3], devices[:3], "DeviceInfo")
    assert prefix.tolist() == counts.iloc[:3].tolist()


def test_sparkov_adapter():
    from fraud.adapters.sparkov import SparkovAdapter, haversine_km
    raw = pd.DataFrame({"trans_date_trans_time": ["2019-01-01 00:00:18", "2019-01-02 13:00:00"],
                        "cc_num": [1234, 1234], "merchant": ["m1", "m2"], "category": ["grocery", "travel"],
                        "amt": [4.97, 107.23], "gender": ["F", "F"], "state": ["NC", "NC"], "lat": [36.0, 36.0],
                        "long": [-81.0, -81.0], "city_pop": [3495, 3495], "dob": ["1988-03-09", "1988-03-09"],
                        "merch_lat": [36.0, 37.0], "merch_long": [-81.0, -81.0], "is_fraud": [0, 1]})
    out = SparkovAdapter(FakeConfig({"data": {"raw": []}})).to_standard(raw)
    assert out["day"].tolist() == [0, 1]
    assert out["timestamp"].tolist() == [18, 86400 + 13 * 3600]
    assert out["distance_to_merchant_km"].iloc[0] == 0
    assert abs(haversine_km(36, -81, 37, -81) - 111.19) < 0.1


def test_csv_adapter_datetime_days_start_at_midnight():
    from fraud.adapters.csv_mapping import CSVMappingAdapter
    raw = pd.DataFrame({"when": ["2024-05-01 23:30:00", "2024-05-02 00:10:00"], "v": [1, 2], "y": [0, 1], "extra": [7, 8]})
    config = FakeConfig({"data": {"raw": "x"}, "adapter": {"columns": {"timestamp": "when", "amount": "v", "label": "y"},
                                                           "timestamp_format": "datetime"}})
    out = CSVMappingAdapter(config).to_standard(raw)
    assert out["day"].tolist() == [0, 1] and out["extra"].tolist() == [7, 8]


def history_frame(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"timestamp": np.sort(rng.integers(0, 10 * 86400, n)), "amount": rng.lognormal(3, 1, n),
                         "sender_id": pd.Series(rng.integers(0, 80, n)).astype("string"),
                         "recipient_id": pd.Series(rng.integers(0, 30, n)).astype("string"),
                         "type": rng.choice(["a", "b"], n), "label": rng.integers(0, 2, n),
                         "day": 0, "colour": rng.choice(["red", "blue", "green"], n)})


def test_entity_history_counts_only_earlier_rows():
    from fraud.generic_features import entity_history
    ts = np.array([0, 10, 20, 3600 + 5, 3600 + 15])
    ids = pd.Series(["a", "a", "b", "a", "a"])
    out = entity_history(ts, np.array([1.0, 2.0, 3.0, 4.0, 5.0]), ids, [1], "s")
    counts = out[[c for c in out if c.endswith("_n_1h")][0]].tolist()
    assert counts == [0, 1, 0, 1, 1]           # 10 s and 3605 s: one earlier "a" within the hour each


def test_features_never_read_later_rows():
    from fraud.generic_features import build_features, fit_encoders
    frame = history_frame()
    spec = {"history": {"sender": {"windows_hours": [1, 24]}, "recipient": {"windows_hours": [24]}},
            "pair_novelty": True, "passthrough_categorical": ["colour"]}
    fit = (frame["timestamp"] < 5 * 86400).to_numpy()
    encoders = fit_encoders(frame, fit, spec)
    full = build_features(frame, encoders, spec)
    cut = 1700
    prefix = build_features(frame.iloc[:cut], encoders, spec)
    pd.testing.assert_frame_equal(full.iloc[:cut], prefix, check_exact=False, rtol=0, atol=1e-9)


def test_encoders_are_fitted_on_the_fit_rows_only():
    from fraud.generic_features import build_features, fit_encoders
    frame = history_frame()
    frame.loc[frame.index[-50:], "colour"] = "violet"     # appears only after the fit period
    spec = {"passthrough_categorical": ["colour"], "history": {}, "pair_novelty": False}
    fit = np.zeros(len(frame), dtype=bool)
    fit[:2000] = True
    encoders = fit_encoders(frame, fit, spec)
    out = build_features(frame, encoders, spec)
    column = [c for c in out if "colour" in c][0]
    late = out[column].iloc[-50:]
    assert late.nunique() == 1 and late.iloc[0] not in set(out[column].iloc[:2000])
