"""IEEE-CIS model v2's card features: correct on small examples, and never changed by later rows."""

import numpy as np
import pandas as pd

from fraud import card_features as cf


def test_amount_zscore_uses_earlier_amounts_only():
    key = pd.Series(["a", "a", "a", "a", "b"])
    amount = pd.Series([10.0, 20.0, 30.0, 100.0, 5.0])
    z = cf.amount_zscore_before(key, amount)
    assert z.iloc[:2].isna().all()
    # Earlier amounts 10 and 20: mean 15, population std 5.
    assert np.isclose(z.iloc[2], (30 - 15) / 5)
    assert np.isnan(z.iloc[4])


def test_first_use_marks_a_new_card_and_value_pair():
    key = pd.Series(["a", "a", "b", "a"])
    device = pd.Series(["x", "x", "x", None])
    flags = cf.first_use(key, device)
    assert flags.iloc[:3].tolist() == [1.0, 0.0, 1.0]
    assert np.isnan(flags.iloc[3])


def test_count_before_counts_earlier_rows_with_the_same_value():
    values = pd.Series(["x", "y", "x", None, "x"])
    counts = cf.count_before(values)
    assert counts.iloc[[0, 1, 2, 4]].tolist() == [0.0, 0.0, 1.0, 2.0]
    assert np.isnan(counts.iloc[3])


def test_linked_cards_join_through_shared_values_but_not_common_ones():
    key = pd.Series(["a", "b", "c", "d"])
    device = pd.Series(["phone1", "phone1", "phone2", "phone1"])
    sizes = cf.linked_cards(key, {"device": device}, max_cards_per_value=2)
    # a alone; b joins a through phone1; c alone; d is the third card on phone1, past the limit.
    assert sizes.tolist() == [1.0, 2.0, 1.0, 1.0]


def test_matured_labels_wait_for_the_delay():
    key = pd.Series(["a", "a", "a", "b"])
    day = pd.Series([1, 30, 31, 40])
    label = pd.Series([1, 0, 0, 0])
    out = cf.matured_labels(key, day, label, delay_days=30)
    assert out["card_matured_frauds"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert out["card_matured_rows"].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_amount_details_count_decimals():
    out = cf.amount_details(pd.Series([10.0, 10.5, 10.25, 68.769]))
    assert out["amount_decimals"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert np.isclose(out["amount_cents"].iloc[3], 0.769, atol=1e-6)


def test_names_and_versions_are_split():
    name, version = cf.name_and_version(pd.Series(["chrome 62.0", "Windows 10", "Mac OS X 10_11_6", None]))
    assert name.iloc[:3].tolist() == ["chrome", "windows", "mac os x"]
    assert np.allclose(version.iloc[:3].to_numpy(), [62.0, 10.0, 10.11])
    assert pd.isna(name.iloc[3]) and np.isnan(version.iloc[3])


def test_fitted_codes_mark_unseen_and_missing_values():
    values = pd.Series(["x", "x", "y", "z", None])
    fit = pd.Series([True, True, True, False, False])
    assert cf.fitted_codes(values, fit).tolist() == [0.0, 0.0, 1.0, cf.UNSEEN, cf.MISSING]


def test_later_rows_never_change_earlier_features():
    rng = np.random.default_rng(3)
    n = 400
    key = pd.Series(rng.choice(list("abcdefgh"), n))
    device = pd.Series(rng.choice(["p1", "p2", "p3", None], n))
    amount = pd.Series(rng.gamma(2.0, 30.0, n))
    day = pd.Series(np.sort(rng.integers(1, 90, n)))
    label = pd.Series(rng.integers(0, 2, n))
    cut = 250

    def build(rows):
        k, d = key.iloc[:rows], device.iloc[:rows]
        return pd.concat([
            cf.amount_zscore_before(k, amount.iloc[:rows]).rename("z"),
            cf.first_use(k, d).rename("first"),
            cf.count_before(d).rename("count"),
            cf.linked_cards(k, {"device": d}, max_cards_per_value=3).rename("linked"),
            cf.matured_labels(k, day.iloc[:rows], label.iloc[:rows], 30),
        ], axis=1)

    pd.testing.assert_frame_equal(build(n).iloc[:cut], build(cut))


def test_matured_labels_skip_rows_without_a_label():
    key = pd.Series(["a", "a", "a"])
    day = pd.Series([1, 2, 60])
    label = pd.Series([1.0, np.nan, np.nan])
    out = cf.matured_labels(key, day, label, delay_days=30)
    assert out["card_matured_rows"].tolist() == [0.0, 0.0, 1.0]
    assert out["card_matured_frauds"].tolist() == [0.0, 0.0, 1.0]
