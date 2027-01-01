"""The dashboard's Results page and IEEE-CIS views read their numbers from the results files, and the
IEEE-CIS replay, which works on rows, refuses to run in the public demo."""

import pytest

from fraud.results import load_metrics
from fraud.service import demo
from fraud.service.settings import get_service_settings


def _compare(client, analyst):
    page = client.get("/ops/results/compare", headers=analyst).json()
    if not page["available"]:
        pytest.skip(f"result sections missing: {page['missing_sections']}")
    return page


def test_the_results_page_shows_three_models_in_order(client, analyst):
    page = _compare(client, analyst)
    assert [m["key"] for m in page["models"]] == ["paysim_v3", "ieee_cis_v1", "ieee_cis_v2"]
    assert [m["dataset"] for m in page["models"]] == ["paysim", "ieee_cis", "ieee_cis"]


def test_paysim_and_ieee_cis_v1_come_from_their_final_tests(client, analyst):
    models = {m["key"]: m for m in _compare(client, analyst)["models"]}
    for key, dataset, section in [("paysim_v3", "paysim", "final_test_reproduction"), ("ieee_cis_v1", "ieee_cis", "final_test")]:
        final = load_metrics(dataset)[section]
        shown = models[key]
        point = final["challenger"]["operating_point"]
        assert shown["pr_auc"]["value"] == final["challenger"]["pr_auc"]["pr_auc"]
        assert shown["roc_auc"]["ci_low"] == final["challenger"]["roc_auc"]["ci_low"]
        assert shown["total_cost"] == point["total_cost"]
        assert shown["legit_blocked"] == point["legit_blocked"]
        assert shown["fraud_caught"] == final["n_fraud"] - point["fraud_allowed"]
        rules = final["rules_on_test"]
        best = next(r for r in rules["rules"] if r["key"] == rules["best_rule"])
        assert shown["best_rule"]["total_cost"] == best["test"]["total_cost"]


def test_ieee_cis_v2_comes_from_its_test_days_at_the_main_cap(client, analyst):
    page = _compare(client, analyst)
    v2 = page["models"][2]
    test = load_metrics("ieee_cis")["model_v2_test_days"]
    point = test["under_v2_costs"][f"cap_{test['main_review_cap']:g}"]["v2"]
    assert v2["pr_auc"]["value"] == test["ranking"]["v2"]["pr_auc"]["pr_auc"]
    assert v2["total_cost"] == point["total_cost"]
    assert v2["fraud_caught"] == point["fraud_caught"]
    assert v2["review_rate"] == point["review_rate"]
    assert v2["review_cap"] == test["main_review_cap"]


def test_the_curves_and_card_groups_are_summaries(client, analyst):
    page = _compare(client, analyst)
    for model in page["models"]:
        recalls = [p["recall"] for p in model["pr_curve"]]
        assert recalls == sorted(recalls) and len(recalls) < 1000      # points of a curve, not rows
    by_card = load_metrics("ieee_cis")["model_v2_by_card_age"]
    shown = {g["group"]: g for g in page["card_age"]["groups"]["v2"]}
    for group, recorded in by_card["v2"].items():
        assert shown[group]["pr_auc"] == recorded["pr_auc"]
        assert shown[group]["n_rows"] == recorded["n_rows"]


def test_ieee_cis_v2_summary_is_the_recorded_sections(client, analyst):
    summary = client.get("/ops/results/datasets/ieee_cis/v2", headers=analyst).json()
    if not summary["available"]:
        pytest.skip(f"result sections missing: {summary['missing_sections']}")
    metrics = load_metrics("ieee_cis")
    assert summary["test_days"]["ranking"] == metrics["model_v2_test_days"]["ranking"]
    assert summary["test_day_curves"]["by_day"] == metrics["model_v2_test_day_curves"]["by_day"]
    assert "kept" not in summary["features"]["v_reduction"]


def test_the_ieee_cis_replay_refuses_in_the_public_demo(client, analyst, monkeypatch):
    monkeypatch.setattr(get_service_settings(), "demo_mode", True)
    monkeypatch.setattr(demo, "_checked_at", 0.0)
    status = client.get("/ops/ieee-cis/status", headers=analyst).json()
    assert status["available"] is False and "Kaggle" in status["reason"]
    for method, path in [("get", "/ops/ieee-cis/replay"), ("post", "/ops/ieee-cis/replay/next"), ("get", "/ops/ieee-cis/queue"),
                         ("get", "/ops/ieee-cis/cases/1"), ("get", "/ops/ieee-cis/simulator")]:
        response = getattr(client, method)(path, headers=analyst)
        assert response.status_code == 403, path
        assert "Kaggle" in response.json()["detail"]


def test_the_ieee_cis_replay_needs_a_signed_in_user(client):
    assert client.get("/ops/ieee-cis/status").status_code == 401


def test_a_folder_report_is_listed_under_its_folder_name(client):
    reports = {d["dataset"]: [r["name"] for r in d["reports"]] for d in client.get("/ops/reports").json()["datasets"]}
    if "model_v2" not in reports.get("ieee_cis", []):
        pytest.skip("reports/ieee_cis/model_v2/REPORT.md not written")
    report = client.get("/ops/reports/ieee_cis/model_v2").json()
    assert report["title"] == "IEEE-CIS model v2"
    assert client.get("/ops/reports/ieee_cis/..%2Fmodel_v2").status_code == 404
