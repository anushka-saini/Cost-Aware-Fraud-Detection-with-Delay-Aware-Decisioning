"""Policy changes (two admins, versions, rollback, preview), batch scoring, the business KPIs and the reports."""

import csv
import io

import pytest
from conftest import needs_model
from sqlalchemy import func, select

from fraud.service import db as database
from fraud.service.settings import DEMO_API_KEY

pytestmark = needs_model
KEY = {"X-API-Key": DEMO_API_KEY}


def active_policy(client, headers) -> dict:
    return client.get("/v1/policy", headers=headers).json()["active"]["policy"]


def with_rule(policy: dict, rule_id: str, enabled: bool) -> dict:
    for rule in policy["rules"]:
        if rule["id"] == rule_id:
            rule["enabled"] = enabled
    return policy


# --- policy -----------------------------------------------------------------------------------------

def test_the_policy_page_data(client, analyst):
    body = client.get("/v1/policy", headers=analyst).json()
    assert body["active"]["version"] == 1 and body["active"]["status"] == "active" and body["pending"] == []
    assert body["thresholds"]["editable"] is False and body["thresholds"]["block"] == 0.71
    assert "recipient_is_new" in body["fields"] and body["actions"] == ["STEP_UP", "BLOCK"]
    exported = client.get("/v1/policy/active.yaml", headers=analyst).text
    assert exported.startswith("# Decision policy version 1") and "large_transfer_to_new_recipient" in exported


def test_a_change_needs_a_second_admin(client, admin, approver, analyst):
    proposed = with_rule(active_policy(client, admin), "whole_balance_drained", True)
    assert client.post("/v1/policy/proposals", json={"policy": proposed, "summary": "try it"},
                       headers=analyst).status_code == 403
    version = client.post("/v1/policy/proposals", json={"policy": proposed, "summary": "step up whole-balance drains"},
                          headers=admin).json()
    assert version["status"] == "proposed" and version["based_on"] == 1 and version["preview"]["rows"] > 0
    assert client.get("/v1/policy", headers=admin).json()["active"]["version"] == 1        # not live yet

    own = client.post(f"/v1/policy/proposals/{version['version']}/approve", json={"note": "fine"}, headers=admin)
    assert own.status_code == 403
    approved = client.post(f"/v1/policy/proposals/{version['version']}/approve", json={"note": "checked the preview"},
                           headers=approver).json()
    assert approved["status"] == "active" and approved["reviewed_by"] == "approver"
    statuses = {v["version"]: v["status"] for v in client.get("/v1/policy/versions", headers=admin).json()["versions"]}
    assert statuses == {1: "superseded", 2: "active"}
    assert client.post("/v1/policy/proposals/2/approve", json={"note": "again"}, headers=approver).status_code == 409


def test_an_earlier_version_can_be_restored(client, admin, approver):
    proposed = with_rule(active_policy(client, admin), "over_single_payment_limit", False)
    v2 = client.post("/v1/policy/proposals", json={"policy": proposed, "summary": "drop the limit"}, headers=admin).json()
    client.post(f"/v1/policy/proposals/{v2['version']}/approve", json={"note": "looks right"}, headers=approver)

    restored = client.post("/v1/policy/rollback", json={"version": 1, "reason": "limit needed after all"}, headers=admin)
    assert restored.status_code == 200 and restored.json()["status"] == "active"
    assert client.get("/v1/policy", headers=admin).json()["active"]["version"] == 1
    assert client.post("/v1/policy/rollback", json={"version": 1, "reason": "again"}, headers=admin).status_code == 409
    actions = [r["action"] for r in client.get("/audit", params={"action": "policy."}, headers=admin).json()["rows"]]
    assert actions == ["policy.rollback", "policy.approve", "policy.propose"]


def test_proposals_can_be_rejected_or_withdrawn(client, admin, approver):
    base = active_policy(client, admin)
    proposal = {"policy": with_rule(base, "blocked_sender", False), "summary": "drop the sender list"}
    first = client.post("/v1/policy/proposals", json=proposal, headers=admin).json()["version"]
    rejected = client.post(f"/v1/policy/proposals/{first}/reject", json={"note": "keep it"}, headers=approver).json()
    proposal["summary"] = "drop the sender list again"
    second = client.post("/v1/policy/proposals", json=proposal, headers=admin).json()["version"]
    withdrawn = client.post(f"/v1/policy/proposals/{second}/reject", json={"note": "my mistake"}, headers=admin).json()
    assert (rejected["status"], withdrawn["status"]) == ("rejected", "withdrawn")
    assert client.get("/v1/policy", headers=admin).json()["active"]["version"] == 1


def test_invalid_or_unchanged_policies_are_refused(client, admin):
    policy = active_policy(client, admin)
    assert client.post("/v1/policy/proposals", json={"policy": policy, "summary": "same"}, headers=admin).status_code == 409
    policy["rules"][0]["action"] = "APPROVE"
    response = client.post("/v1/policy/proposals", json={"policy": policy, "summary": "bad"}, headers=admin)
    assert response.status_code == 422 and "action must be one of" in response.json()["detail"]


def test_the_preview_compares_with_the_active_policy(client, analyst):
    policy = active_policy(client, analyst)
    policy["rules"].append({"id": "every_transfer", "description": "Every transfer", "action": "STEP_UP",
                            "when": {"all": [{"field": "type", "op": "==", "value": "TRANSFER"}]}})
    preview = client.post("/v1/policy/preview", json={"policy": policy}, headers=analyst).json()
    before, after = preview["active"], preview["proposed"]
    assert sum(before["counts"].values()) == sum(after["counts"].values()) == preview["rows"]
    assert after["rule_matches"]["every_transfer"] > 0 and after["counts"]["APPROVE"] <= before["counts"]["APPROVE"]
    assert preview["change"]["STEP_UP"] == after["counts"]["STEP_UP"] - before["counts"]["STEP_UP"]
    assert before["fraud"]["total"] == preview["fraud_rows"]
    assert after["cost"] - before["cost"] == pytest.approx(preview["change"]["cost"])


# --- batch ------------------------------------------------------------------------------------------

BATCH = """step,type,amount,nameOrig,nameDest,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest,isFraud
340,PAYMENT,120.5,C_1,M_SHOP,5000,4879.5,0,0,0
341,TRANSFER,1595587.46,C_2,C_MULE,1595587.46,0,0,0,1
342,TRANSFER,1595587.46,C_3,C_MULE,1595587.46,0,0,0,1
"""


def count(table) -> int:
    with database.SessionLocal() as s:
        return s.scalar(select(func.count()).select_from(table))


def test_a_batch_file_gets_a_decision_per_row(client, analyst):
    stored = count(database.Transaction)
    response = client.post("/v1/batch?filename=sample.csv", content=BATCH, headers={**KEY, "Content-Type": "text/csv"})
    assert response.status_code == 201
    job = response.json()
    summary = job["summary"]
    assert job["rows"] == summary["rows"] == 3 and summary["label_column"] == "isFraud"
    assert sum(d["count"] for d in summary["decisions"].values()) == 3
    assert summary["with_labels"]["fraud"] == 2
    assert count(database.Transaction) == stored and count(database.Assessment) == 0      # nothing stored

    rows = list(csv.DictReader(io.StringIO(client.get(job["results_url"], headers=KEY).text)))
    assert [r["row"] for r in rows] == ["1", "2", "3"] and rows[1]["nameDest"] == "C_MULE"
    assert all(r["decision"] in ("APPROVE", "STEP_UP", "BLOCK") for r in rows)
    # The third row is the recipient's second payment in the file, so it is not a first-time recipient.
    assert "large_transfer_to_new_recipient" in rows[1]["rule_hits"] and rows[2]["rule_hits"] == ""

    signed_in = client.post("/v1/batch", content=BATCH, headers={**analyst, "Content-Type": "text/csv"})
    assert signed_in.status_code == 201 and signed_in.json()["submitted_by"] == "analyst"
    assert len(client.get("/v1/batch", headers=analyst).json()["batches"]) == 2


def test_unreadable_batch_files_are_refused(client):
    headers = {**KEY, "Content-Type": "text/csv"}
    assert client.post("/v1/batch", content="step,amount\n1,2\n", headers=headers).status_code == 422
    bad_type = BATCH.replace("PAYMENT", "GIFT")
    response = client.post("/v1/batch", content=bad_type, headers=headers)
    assert response.status_code == 422 and "rows 1" in response.json()["detail"]
    assert client.post("/v1/batch", content=BATCH.splitlines()[0] + "\n", headers=headers).status_code == 422
    assert client.post("/v1/batch", content=BATCH, headers={"Content-Type": "text/csv"}).status_code == 401


# --- KPIs and reports -----------------------------------------------------------------------------------

def test_business_kpis(client, analyst):
    empty = client.get("/v1/kpis", headers=analyst).json()
    assert empty["scored_payments"] == 0 and empty["step_up_rate"]["value"] is None
    assert empty["p95_decision_ms"]["value"] is None and empty["fraud_loss_prevented"]["value"] == 0

    raw = {"step": 340, "type": "TRANSFER", "amount": 1595587.46, "nameOrig": "C_2", "nameDest": "C_KPI",
           "oldbalanceOrg": 1595587.46, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    client.post("/v1/decisions", json={"transaction": raw}, headers={**KEY, "Idempotency-Key": "kpi-1"})
    kpis = client.get("/v1/kpis", headers=analyst).json()
    assert kpis["scored_payments"] == 1 and kpis["decisions_api"]["count"] == 1
    assert kpis["p95_decision_ms"]["value"] > 0 and kpis["p95_decision_ms"]["count"] == 1
    for name in ("fraud_loss_prevented", "money_at_risk_in_queue", "step_up_rate", "false_block_rate",
                 "analyst_workload", "p95_decision_ms"):
        assert kpis[name]["definition"]
    assert client.get("/v1/kpis").status_code == 401


def test_stage_reports_are_served(client):
    datasets = {d["dataset"]: d["reports"] for d in client.get("/reports").json()["datasets"]}
    assert "paysim" in datasets and "archive" not in datasets
    names = [r["name"] for r in datasets["paysim"]]
    assert names[:2] == ["REPORT", "MODEL_CARD"] and "05_models" in names
    report = client.get("/reports/paysim/05_models").json()
    assert report["title"] == "05 Models" and report["markdown"].startswith("# 05 Models")
    assert client.get("/reports/paysim/nope").status_code == 404
    assert client.get("/reports/archive/06_cross_dataset_summary").status_code == 404
    assert client.get("/reports/paysim/..%2F..%2Fpyproject").status_code == 404
    figure = client.get("/reports/paysim/figures/01_daily_volume.png")
    assert figure.status_code == 200 and figure.headers["content-type"] == "image/png"
