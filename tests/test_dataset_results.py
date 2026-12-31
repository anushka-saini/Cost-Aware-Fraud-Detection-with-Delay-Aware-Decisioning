"""The Model lab's IEEE-CIS tab reads summary numbers from results/ieee_cis/metrics.json."""

import pytest

from fraud.results import load_metrics


def test_unknown_datasets_are_refused(client, analyst):
    assert client.get("/ops/results/datasets/paysim_rows", headers=analyst).status_code == 404


def test_the_ieee_cis_tab_shows_the_recorded_final_test(client, analyst):
    metrics = load_metrics("ieee_cis")
    if "final_test" not in metrics:
        pytest.skip("the IEEE-CIS pipeline has not reached its final test")
    summary = client.get("/ops/results/datasets/ieee_cis", headers=analyst).json()
    final = metrics["final_test"]
    assert summary["available"]
    assert summary["final_test"]["verdict"] == final["verdict"]
    assert summary["final_test"]["challenger"]["total_cost"] == final["challenger"]["operating_point"]["total_cost"]
    assert summary["final_test"]["incumbent"]["pr_auc"]["value"] == final["incumbent"]["pr_auc"]["pr_auc"]
    assert summary["decisions"]["calibration"] == metrics["decisions"]["calibration"]["method"]
    # Summary numbers only: nothing in the answer is a list of transactions.
    assert "rows" not in summary and "transactions" not in summary


def test_the_ieee_cis_tab_shows_the_checks_after_the_final_test(client, analyst):
    metrics = load_metrics("ieee_cis")
    if "test_day_sensitivity" not in metrics:
        pytest.skip("the checks after the IEEE-CIS final test have not run")
    summary = client.get("/ops/results/datasets/ieee_cis", headers=analyst).json()
    recorded = metrics["test_day_sensitivity"]
    shown = summary["after_final_test"]
    logreg = recorded["logistic_regression_on_test_days"]
    assert shown["logistic_regression"]["pr_auc"]["value"] == logreg["pr_auc"]["pr_auc"]
    recorded_rows = recorded["thresholds_by_review_cost"]["rows"]
    assert [r["review_cost"] for r in shown["rechosen_thresholds"]] == [r["review_cost"] for r in recorded_rows]
    for row, source in zip(shown["rechosen_thresholds"], recorded_rows, strict=True):
        assert row["total_cost"] == source["test_days"]["total_cost"]
        assert row["legit_blocked"] == source["test_days"]["legit_blocked"]
