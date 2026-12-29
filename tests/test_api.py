"""Endpoint tests: scoring, review queue, auth and roles, labels, registry, audit, live feed."""

import pytest
from conftest import needs_model

from fraud.service.core import get_scorer

pytestmark = needs_model

RAW = {"step": 10, "type": "TRANSFER", "amount": 250000.0, "nameDest": "C_TEST", "nameOrig": "C_ORIG",
       "oldbalanceOrg": 250000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
LEGACY = {"amount": 1595587.46, "origin_balance_error": 0, "destination_balance_error": 1595587.46,
          "destination_balance_is_zero": 1, "destination_is_first_transaction": 1, "type_TRANSFER": True, "step": 5}


def EXPLAINED_INPUTS():
    """What an explanation lists: every model input, with the two hour columns merged into one."""
    return (set(get_scorer().feature_columns) - {"hour_sin", "hour_cos"}) | {"hour_of_day"}


def review_payload():
    """A raw transaction the active model sends to REVIEW (found by trying a few shapes)."""
    scorer = get_scorer()
    for amount in (900.0, 5000.0, 20000.0, 60000.0, 150000.0, 400000.0, 1200000.0):
        for kind in ("CASH_OUT", "TRANSFER"):
            for new_dest in (0.0, amount):
                txn = {**RAW, "type": kind, "amount": amount, "oldbalanceOrg": amount, "newbalanceDest": new_dest}
                scored = scorer.score_transaction(
                    step=txn["step"], type=kind, amount=amount, old_balance_origin=amount, new_balance_origin=0.0,
                    old_balance_destination=0.0, new_balance_destination=new_dest)
                if scored["tier"] == "REVIEW":
                    return txn
    pytest.skip("could not construct a REVIEW-tier transaction for the active model")


@pytest.fixture
def case_id(client, analyst):
    scored = client.post("/ops/score", json=review_payload()).json()
    assert scored["tier"] == "REVIEW"
    cases = client.get("/ops/cases", headers=analyst).json()["cases"]
    return next(c["id"] for c in cases if c["assessment_id"] == scored["assessment_id"])


def test_health_and_model_info(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/ops/models/active").json()
    assert info["feature_columns"] == get_scorer().feature_columns
    assert info["thresholds"]["t_review"] <= info["thresholds"]["t_block"]
    # The leaky whole-hour totals must not be model inputs any more.
    assert not {"total_transactions", "total_transaction_amount", "avg_transaction_amount"} & set(info["feature_columns"])


def test_every_response_carries_a_request_id(client):
    response = client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert response.headers["X-Request-ID"] == "trace-123"
    assert client.get("/health").headers["X-Request-ID"]
    missing = client.get("/ops/cases/1")
    assert missing.status_code == 401 and missing.json()["request_id"] == missing.headers["X-Request-ID"]


def test_score_returns_a_tier_and_builds_history(client):
    first = client.post("/ops/score", json=RAW).json()
    assert first["tier"] in {"ALLOW", "REVIEW", "BLOCK"}
    assert 0.0 <= first["fraud_probability"] <= 1.0
    assert first["features"]["destination_is_first_transaction"] == 1
    # The same recipient again: the feature store now knows about the first transaction.
    second = client.post("/ops/score", json={**RAW, "step": 12}).json()
    assert second["features"]["destination_is_first_transaction"] == 0
    assert second["features"]["destination_transactions_last_24h"] == 1
    assert second["features"]["destination_avg_previous_amount"] == RAW["amount"]


def test_recorded_transactions_count_as_history(client):
    assert client.post("/ops/history", json={"nameDest": "C_TEST", "step": 3, "amount": 100.0}).status_code == 200
    scored = client.post("/ops/score", json=RAW).json()
    assert scored["features"]["destination_is_first_transaction"] == 0
    assert scored["features"]["destination_avg_previous_amount"] == 100.0


def test_score_validates_input(client):
    bad_type = client.post("/ops/score", json={**RAW, "type": "WIRE"})
    assert bad_type.status_code == 422 and bad_type.json()["errors"][0]["field"] == "type"
    assert client.post("/ops/score", json={**RAW, "amount": -1}).status_code == 422
    assert client.post("/ops/score", json={k: v for k, v in RAW.items() if k != "nameDest"}).status_code == 422


def test_score_response_has_the_documented_fields(client):
    scored = client.post("/ops/score", json=RAW).json()
    assert set(scored) >= {"assessment_id", "fraud_probability", "tier", "reasons", "thresholds_used", "anomaly_score"}


def test_explain_ignores_the_removed_hourly_fields(client):
    plain = client.post("/ops/explain", json=LEGACY).json()
    with_hourly = client.post("/ops/explain", json={**LEGACY, "total_transactions": 10, "total_transaction_amount": 1.0,
                                                    "avg_transaction_amount": 0.1}).json()
    assert plain["fraud_probability"] == with_hourly["fraud_probability"]


def test_flagged_transactions_come_with_reasons(client):
    scored = client.post("/ops/score", json=review_payload()).json()
    assert scored["tier"] == "REVIEW"
    assert 1 <= len(scored["reasons"]) <= 3


def test_explain_lists_every_feature(client):
    explained = client.post("/ops/explain", json=LEGACY).json()
    assert {c["feature"] for c in explained["contributions"]} == EXPLAINED_INPUTS()
    assert explained["units"] in {"probability", "log-odds"}
    # A transfer is never described as "being a payment": false flags read as their absence.
    labels = {c["feature"]: c["label"] for c in explained["contributions"]}
    assert labels["type_TRANSFER"] == "this being a transfer" and labels["type_PAYMENT"] == "this not being a payment"


def test_customer_choice_is_logged_once(client):
    scored = client.post("/ops/score", json=RAW).json()
    confirm = {"assessment_id": scored["assessment_id"], "user_proceeded": False}
    assert client.post("/ops/customer-choices", json=confirm).json() == {"status": "logged"}
    assert "error" in client.post("/ops/customer-choices", json=confirm).json()
    assert "error" in client.post("/ops/customer-choices", json={"assessment_id": "nope", "user_proceeded": True}).json()
    rows = client.get("/ops/customer-choices").json()["rows"]
    assert rows[-1]["assessment_id"] == scored["assessment_id"] and rows[-1]["user_proceeded"] is False


def test_login_and_roles(client, analyst, admin):
    assert client.get("/ops/auth/me", headers=analyst).json() == {"username": "analyst", "role": "analyst"}
    assert client.get("/ops/auth/me", headers=admin).json()["role"] == "admin"
    assert client.post("/ops/auth/login", json={"username": "analyst", "password": "wrong"}).status_code == 401
    assert client.post("/ops/auth/login", json={"username": "nobody", "password": "x"}).status_code == 401


SIGNED_IN_PATHS = ["/ops/cases", "/ops/audit", "/ops/models", "/ops/monitoring/drift", "/ops/overview", "/ops/labels",
                   "/ops/simulator/scores", "/ops/results/model_comparison", "/ops/results/explainability"]


@pytest.mark.parametrize("path", SIGNED_IN_PATHS)
def test_operations_endpoints_require_a_token(client, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"Authorization": "Bearer not-a-token"}).status_code == 401


def test_admin_only_endpoints_reject_analysts(client, analyst, admin):
    proposal = {"t_review": 0.001, "t_block": 0.8, "cost_false_block": 5, "cost_review": 1, "split": "eval_2",
                "rationale": "fewer reviews at the same fraud loss"}
    assert client.post("/ops/thresholds/proposals", json=proposal, headers=analyst).status_code == 403
    assert client.post("/ops/models/rollback", json={"reason": "testing"}, headers=analyst).status_code == 403
    before = client.get("/ops/models/active").json()["thresholds"]
    accepted = client.post("/ops/thresholds/proposals", json=proposal, headers=admin).json()
    assert accepted == {"status": "proposal_recorded", "applied": False}
    assert client.get("/ops/models/active").json()["thresholds"] == before          # a proposal never changes production
    logged = client.get("/ops/audit", params={"action": "thresholds.propose"}, headers=admin).json()["rows"]
    assert logged[0]["detail"]["t_block"] == 0.8 and logged[0]["detail"]["current"] == before
    reversed_ = {**proposal, "t_review": 0.9, "t_block": 0.1}
    assert client.post("/ops/thresholds/proposals", json=reversed_, headers=admin).status_code == 422


def test_review_tier_opens_a_case_with_full_detail(client, analyst, case_id):
    detail = client.get(f"/ops/cases/{case_id}", headers=analyst).json()
    assert detail["status"] == "open" and detail["tier"] == "REVIEW"
    assert detail["transaction"]["name_dest"] == "C_TEST"
    # Only a model with an anomaly detector (model v2) gives an anomaly score; model v3 sends null.
    has_detector = get_scorer().autoencoder is not None
    assert (detail["scores"]["anomaly_score"] is not None) == has_detector
    assert {c["feature"] for c in detail["explanation"]["contributions"]} == EXPLAINED_INPUTS()
    assert not any(reason.startswith("this not being") for reason in detail["reasons"])
    assert any(e["action"] == "assessment.review" for e in detail["audit_trail"])
    assert client.get("/ops/cases/999999", headers=analyst).status_code == 404


def test_allowed_transactions_do_not_open_cases(client, analyst):
    payload = {**RAW, "type": "PAYMENT", "amount": 12.5, "oldbalanceOrg": 5000.0, "newbalanceOrig": 4987.5,
               "oldbalanceDest": 100.0, "newbalanceDest": 112.5}
    scored = client.post("/ops/score", json=payload).json()
    if scored["tier"] == "ALLOW":
        assert client.get("/ops/cases", params={"status": "all"}, headers=analyst).json()["total"] == 0


def test_decision_needs_a_note_and_closes_the_case(client, analyst, case_id):
    url = f"/ops/cases/{case_id}/decision"
    assert client.post(url, json={"action": "decline"}, headers=analyst).status_code == 422
    assert client.post(url, json={"action": "decline", "note": ""}, headers=analyst).status_code == 422
    done = client.post(f"/ops/cases/{case_id}/decision", json={"action": "decline", "note": "customer did not recognise it"},
                       headers=analyst)
    assert done.json()["status"] == "declined"
    detail = client.get(f"/ops/cases/{case_id}", headers=analyst).json()
    assert detail["decided_by"] == "analyst" and detail["closed_at"]
    assert detail["decisions"][-1]["note"] == "customer did not recognise it"
    assert any(e["action"] == "case.decline" for e in detail["audit_trail"])
    # Deciding twice is refused, and the decline became a fraud label for retraining.
    again = client.post(f"/ops/cases/{case_id}/decision", json={"action": "approve", "note": "changed my mind"}, headers=analyst)
    assert again.status_code == 409
    labels = client.get("/ops/labels", headers=analyst).json()["rows"]
    assert labels[-1]["is_fraud"] is True and labels[-1]["source"] == "analyst"
    assert labels[-1]["transaction_id"] == str(detail["transaction"]["id"])


def test_escalated_cases_wait_for_an_admin(client, analyst, admin, case_id):
    client.post(f"/ops/cases/{case_id}/decision", json={"action": "escalate", "note": "unsure, large amount"}, headers=analyst)
    assert client.get("/ops/cases", params={"status": "escalated"}, headers=analyst).json()["total"] == 1
    blocked = client.post(f"/ops/cases/{case_id}/decision", json={"action": "approve", "note": "looks fine"}, headers=analyst)
    assert blocked.status_code == 403
    resolved = client.post(f"/ops/cases/{case_id}/decision", json={"action": "approve", "note": "verified with the customer"},
                           headers=admin)
    assert resolved.json()["status"] == "approved"


def test_queue_sorting_filtering_and_bulk_decisions(client, analyst):
    base = review_payload()
    for i, name in enumerate(["C_A", "C_B", "C_C"]):
        client.post("/ops/score", json={**base, "nameDest": name, "step": 20 + i})
    listing = client.get("/ops/cases", params={"sort": "age"}, headers=analyst).json()
    assert listing["total"] == 3 and listing["counts_by_status"] == {"open": 3}
    assert [c["name_dest"] for c in listing["cases"]] == ["C_A", "C_B", "C_C"]
    assert client.get("/ops/cases", params={"q": "C_B"}, headers=analyst).json()["total"] == 1
    assert client.get("/ops/cases", params={"q": "%"}, headers=analyst).json()["total"] == 0     # not a wildcard
    assert client.get("/ops/cases", params={"sort": "nonsense"}, headers=analyst).status_code == 422
    ids = [c["id"] for c in listing["cases"]]
    bulk = client.post("/ops/cases/bulk-decision", json={"case_ids": [*ids[:2], 424242], "action": "approve",
                                                     "note": "known merchant payouts"}, headers=analyst).json()
    assert bulk["decided"] == ids[:2] and bulk["failed"][0]["case_id"] == 424242
    assert client.get("/ops/cases", headers=analyst).json()["total"] == 1
    note = client.post(f"/ops/cases/{ids[2]}/notes", json={"note": "called the customer, no answer"}, headers=analyst)
    assert note.status_code == 200
    assert client.get(f"/ops/cases/{ids[2]}", headers=analyst).json()["notes"][-1]["author"] == "analyst"


def test_labels_are_stored_with_maturity(client, analyst):
    label = {"transaction_id": "tx-1", "is_fraud": True, "source": "chargeback", "transaction_step": 300,
             "decided_step": 310, "note": "confirmed by the bank"}
    stored = client.post("/ops/labels", json=label, headers=analyst).json()
    assert stored["usable_for_training_from_step"] == 300 + int(stored["label_maturity_days"] * 24)
    early = client.get("/ops/labels", params={"as_of_step": 320}, headers=analyst).json()["rows"][-1]
    late = client.get("/ops/labels", params={"as_of_step": 400}, headers=analyst).json()["rows"][-1]
    assert early["mature"] is False and late["mature"] is True
    backwards = {**label, "transaction_id": "tx-2", "decided_step": 200}
    assert client.post("/ops/labels", json=backwards, headers=analyst).status_code == 422


def test_model_registry_lists_versions_and_rolls_back(client, analyst, admin):
    listing = client.get("/ops/models", headers=analyst).json()
    versions = [v["version"] for v in listing["versions"]]
    assert listing["active"] == versions[-1]
    assert [v["is_active"] for v in listing["versions"]].count(True) == 1
    if len(versions) < 2:
        pytest.skip("only one registered version: nothing to roll back to")
    try:
        rolled = client.post("/ops/models/rollback", json={"reason": "testing rollback"}, headers=admin).json()
        assert rolled == {"status": "activated", "from": versions[-1], "active": versions[-2]}
        assert client.get("/health").json()["model"]["version"] == versions[-2]
        unknown = client.post("/ops/models/rollback", json={"version": "v999", "reason": "bad version"}, headers=admin)
        assert unknown.status_code == 404
        entry = client.get("/ops/audit", params={"action": "model.activate"}, headers=admin).json()["rows"][0]
        assert entry["detail"]["reason"] == "testing rollback" and entry["actor"] == "admin"
    finally:
        client.post("/ops/models/rollback", json={"version": versions[-1], "reason": "restore after test"}, headers=admin)
    assert client.get("/health").json()["model"]["version"] == versions[-1]


def test_monitoring_and_overview(client, analyst):
    client.post("/ops/score", json=RAW)
    drift = client.get("/ops/monitoring/drift", headers=analyst).json()
    assert drift["status"] in {"ok", "warning", "alert", "no_reports"} and drift["live"]["assessments"] == 1
    overview = client.get("/ops/overview", headers=analyst).json()
    assert overview["kpis"]["scored_total"] == 1 and overview["kpis"]["active_model"]["version"]
    assert sum(sum(b[t] for t in ("ALLOW", "REVIEW", "BLOCK")) for b in overview["tier_mix"]) == 1


def test_model_lab_numbers_come_from_metrics_json(client, analyst):
    from fraud.results import load_metrics

    lab = client.get("/ops/results/model_comparison", headers=analyst).json()
    if not lab["available"]:
        pytest.skip("the model v3 result sections have not been produced")
    metrics = load_metrics()
    held = metrics["final_test"]
    assert lab["held_out"]["v3"]["pr_auc"] == held["v3"]["pr_auc"]
    assert lab["held_out"]["v3"]["total_cost"] == held["v3"]["operating_point"]["total_cost"]
    assert lab["held_out"]["deploy_v3"] == held["deploy_v3"]
    assert [h["version"] for h in lab["history"]][-2:] == ["V2", "V3"]
    rows = {r["key"]: r for r in lab["validation"]["leaderboard"]}
    assert rows.keys() == metrics["model_comparison"]["leaderboard"].keys()
    assert rows[lab["final_model_key"]]["verdict_vs_v3"] == "reference"


def test_demo_scenarios_get_the_decision_they_were_picked_for(client, analyst):
    from fraud.service.core import get_scorer

    data = client.get("/ops/results/explainability", headers=analyst).json()
    scorer = get_scorer()
    if not data["scenarios"] or scorer.version != "v3":
        pytest.skip("scenarios are built for model v3 by scripts/explainability.py")
    for scenario in data["scenarios"]:
        body = {k: v for k, v in scenario["features"].items() if k not in ("hour_sin", "hour_cos")}
        result = client.post("/ops/explain", json={**body, "step": scenario["transaction"]["step"]}).json()
        assert scorer.tier(result["fraud_probability"]) == scenario["expected_tier"], scenario["id"]
        assert result["contributions"]


def test_audit_log_search_and_csv_export(client, analyst, case_id):
    client.post(f"/ops/cases/{case_id}/decision", json={"action": "approve", "note": "regular supplier"}, headers=analyst)
    everything = client.get("/ops/audit", headers=analyst).json()
    assert everything["total"] >= 3 and "case.approve" in everything["actions"]
    mine = client.get("/ops/audit", params={"actor": "analyst", "action": "case."}, headers=analyst).json()
    assert [r["action"] for r in mine["rows"]] == ["case.approve"]
    assert client.get("/ops/audit", params={"q": "no-such-thing"}, headers=analyst).json()["total"] == 0
    export = client.get("/ops/audit/export.csv", params={"action": "case."}, headers=analyst)
    assert export.headers["content-type"].startswith("text/csv")
    lines = export.text.strip().splitlines()
    assert lines[0].startswith("id,at,actor") and len(lines) == 2 and "regular supplier" in lines[1]


def test_replay_feed_requires_a_token_and_replays_transactions(client, analyst, tmp_path, monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    from fraud.service.routers import replay_feed
    replay = tmp_path / "replay.csv"
    replay.write_text(
        "step,type,nameOrig,nameDest,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest,actual_fraud\n"
        "340,PAYMENT,C1,M1,12.5,5000,4987.5,0,0,0\n"
        "340,TRANSFER,C2,C9,250000,250000,0,0,0,1\n"
        "341,CASH_OUT,C3,C9,250000,250000,0,0,250000,1\n", encoding="utf-8")
    original = replay_feed.load_replay
    monkeypatch.setattr(replay_feed, "load_replay", lambda path=None: original(replay))

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ops/stream?token=bad") as ws:
            ws.receive_json()

    token = analyst["Authorization"].split()[1]
    with client.websocket_connect(f"/ops/stream?token={token}&speed=200&restart=true") as ws:
        assert ws.receive_json() == {"event": "start", "total": 3, "offset": 0, "speed": 200.0}
        events = [ws.receive_json() for _ in range(3)]
        assert ws.receive_json() == {"event": "end", "sent": 3}
    assert [e["position"] for e in events] == [1, 2, 3]
    assert all(e["tier"] in {"ALLOW", "REVIEW", "BLOCK"} and "anomaly_score" in e for e in events)
    assert events[1]["actual_fraud"] == 1 and events[2]["name_dest"] == "C9"
    # Replayed transactions went through the real scoring path, so they are stored.
    assert client.get("/ops/overview", headers=analyst).json()["kpis"]["scored_total"] == 3

