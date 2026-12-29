"""The decisions API: API keys, idempotency, rules with the model, the step-up check and its outcomes."""

import uuid
from datetime import timedelta

import pytest
from conftest import needs_model
from sqlalchemy import func, select

from fraud.service import db as database
from fraud.service.api_keys import limiter
from fraud.service.core import get_scorer
from fraud.service.settings import DEMO_API_KEY

pytestmark = needs_model
KEY = {"X-API-Key": DEMO_API_KEY}


@pytest.fixture(autouse=True)
def fresh_limits():
    limiter.reset()


def txn_for_tier(tier: str) -> dict:
    """A payment the model puts in ``tier`` when its recipient is new (found by trying a few shapes).
    Amounts stay under 1,000,000 so the starting policy's large-transfer rule does not apply."""
    scorer = get_scorer()
    for step in (350, 340):                       # 2 pm and 4 am: the time of day is one of the inputs
        for amount in (120.0, 900.0, 5000.0, 20000.0, 60000.0, 150000.0, 400000.0, 900000.0):
            for kind in ("PAYMENT", "CASH_OUT", "TRANSFER"):
                for drained in (True, False):
                    for destination_after in (0.0, amount):
                        before = amount if drained else amount * 3
                        scored = scorer.score_transaction(step=step, type=kind, amount=amount, old_balance_origin=before,
                                                          new_balance_origin=before - amount, old_balance_destination=0.0,
                                                          new_balance_destination=destination_after)
                        if scored["tier"] == tier:
                            return {"step": step, "type": kind, "amount": amount, "nameOrig": "C_SENDER",
                                    "oldbalanceOrg": before, "newbalanceOrig": before - amount, "oldbalanceDest": 0.0,
                                    "newbalanceDest": destination_after}
    pytest.skip(f"could not construct a {tier}-tier payment for the active model")


def payment(tier: str) -> dict:
    return {"transaction": {**txn_for_tier(tier), "nameDest": f"C_{uuid.uuid4().hex[:12]}"}}


def decide(client, body, key=None, headers=None):
    return client.post("/v1/decisions", json=body, headers={**KEY, "Idempotency-Key": key or uuid.uuid4().hex,
                                                             **(headers or {})})


def count(table) -> int:
    with database.SessionLocal() as s:
        return s.scalar(select(func.count()).select_from(table))


def test_decisions_need_a_valid_api_key(client):
    body = payment("ALLOW")
    assert client.post("/v1/decisions", json=body, headers={"Idempotency-Key": "a"}).status_code == 401
    bad = client.post("/v1/decisions", json=body, headers={"X-API-Key": "fdk_demo_wrong", "Idempotency-Key": "a"})
    assert bad.status_code == 401
    assert client.post("/v1/decisions", json=body, headers={"X-API-Key": "not-a-key", "Idempotency-Key": "a"}).status_code == 401


def test_an_idempotency_key_is_required(client):
    assert client.post("/v1/decisions", json=payment("ALLOW"), headers=KEY).status_code == 422


def test_client_id_must_match_the_key(client):
    assert decide(client, {**payment("ALLOW"), "client_id": "someone-else"}).status_code == 403
    assert decide(client, {**payment("ALLOW"), "client_id": "demo-payments-app"}).status_code == 201


def test_an_approved_payment_has_the_full_answer(client):
    response = decide(client, {**payment("ALLOW"), "client_reference": "order-17"})
    assert response.status_code == 201 and response.headers["Idempotent-Replayed"] == "false"
    body = response.json()
    assert body["decision"] == "APPROVE" and body["final_decision"] == "APPROVE" and body["status"] == "decided"
    assert body["decision_id"].startswith("d-") and body["client_reference"] == "order-17"
    assert body["model"]["version"] == get_scorer().version and body["model"]["tier"] == "ALLOW"
    assert body["model"]["thresholds"] == {"step_up": get_scorer().t_review, "block": get_scorer().t_block}
    assert body["policy_version"] == 1 and body["rule_hits"] == [] and body["step_up"] is None
    assert body["latency_ms"] > 0 and body["summary"].startswith("Approved")
    assert 0 <= body["fraud_probability"] < get_scorer().t_review


def test_a_blocked_payment_comes_with_model_reasons(client):
    body = decide(client, payment("BLOCK")).json()
    assert body["decision"] == "BLOCK" and body["final_decision"] == "BLOCK"
    assert body["reasons"] and all(r["source"] == "model" for r in body["reasons"])
    assert count(database.AnalystCase) == 0            # a block opens no case


def test_the_review_tier_becomes_a_step_up_without_a_case(client):
    body = decide(client, payment("REVIEW")).json()
    assert body["decision"] == "STEP_UP" and body["status"] == "step_up_pending" and body["final_decision"] is None
    assert body["step_up"]["channel"] == "sms" and body["step_up"]["attempts_left"] == 3
    assert len(body["step_up"]["simulated_code"]) == 6      # development: the code stands in for the text message
    assert count(database.AnalystCase) == 0


def test_a_retry_with_the_same_key_returns_the_stored_answer(client):
    body = payment("REVIEW")
    first = decide(client, body, key="pay-1")
    again = decide(client, body, key="pay-1")
    assert again.status_code == 200 and again.headers["Idempotent-Replayed"] == "true"
    assert again.json()["decision_id"] == first.json()["decision_id"]
    assert count(database.Assessment) == 1 and count(database.StepUpChallenge) == 1      # scored once

    changed = {"transaction": {**body["transaction"], "amount": body["transaction"]["amount"] + 1}}
    assert decide(client, changed, key="pay-1").status_code == 409


def test_keys_belong_to_one_client(client, admin):
    other = client.post("/ops/api-keys", json={"name": "other-app"}, headers=admin).json()["api_key"]
    body = payment("ALLOW")
    mine = decide(client, body, key="shared-key").json()
    theirs = client.post("/v1/decisions", json=body, headers={"X-API-Key": other, "Idempotency-Key": "shared-key"})
    assert theirs.status_code == 201 and theirs.json()["decision_id"] != mine["decision_id"]
    assert client.get(f"/v1/decisions/{mine['decision_id']}", headers={"X-API-Key": other}).status_code == 404


def test_rules_make_a_decision_stricter(client, admin, approver):
    body = payment("ALLOW")
    policy = client.get("/ops/policy", headers=admin).json()["active"]["policy"]
    policy["lists"]["blocked_recipients"] = [body["transaction"]["nameDest"]]
    version = client.post("/ops/policy/proposals", json={"policy": policy, "summary": "block a mule account"},
                          headers=admin).json()["version"]
    client.post(f"/ops/policy/proposals/{version}/approve", json={"note": "checked"}, headers=approver)

    result = decide(client, body).json()
    assert result["decision"] == "BLOCK" and result["model"]["tier"] == "ALLOW" and result["policy_version"] == version
    assert result["rule_hits"][0]["rule_id"] == "blocked_recipient"
    assert result["reasons"][0] == {"source": "rule", "code": "blocked_recipient",
                                    "message": "The recipient is on the blocked list"}
    assert result["summary"] == "Blocked: the recipient is on the blocked list."


def test_a_large_transfer_to_a_new_recipient_is_stepped_up(client):
    txn = {"step": 340, "type": "TRANSFER", "amount": 2_000_000.0, "nameOrig": "C_RICH", "nameDest": "C_NEW_PAYEE",
           "oldbalanceOrg": 9_000_000.0, "newbalanceOrig": 7_000_000.0, "oldbalanceDest": 0.0, "newbalanceDest": 2_000_000.0}
    result = decide(client, {"transaction": txn}).json()
    assert "large_transfer_to_new_recipient" in [h["rule_id"] for h in result["rule_hits"]]
    assert result["decision"] in ("STEP_UP", "BLOCK")


def test_the_right_code_approves_and_records_a_label(client, analyst):
    request = payment("REVIEW")
    body = decide(client, request).json()
    url, code = f"/v1/decisions/{body['decision_id']}/verify", body["step_up"]["simulated_code"]
    wrong = "000000" if code != "000000" else "111111"

    first = client.post(url, json={"code": wrong}, headers=KEY).json()
    assert first["result"] == "wrong_code" and first["attempts_left"] == 2 and first["status"] == "step_up_pending"
    passed = client.post(url, json={"code": code}, headers=KEY).json()
    assert passed["result"] == "passed" and passed["final_decision"] == "APPROVE" and passed["status"] == "verified"
    assert passed["label"]["is_fraud"] is False
    assert passed["label"]["usable_for_training_from_step"] == request["transaction"]["step"] + 48
    assert client.post(url, json={"code": code}, headers=KEY).status_code == 409

    view = client.get(f"/v1/decisions/{body['decision_id']}", headers=KEY).json()
    assert view["status"] == "verified" and view["step_up"]["status"] == "passed" and "simulated_code" in view["step_up"]
    labels = client.get("/ops/labels", headers=analyst).json()["rows"]
    assert [(r["is_fraud"], r["source"]) for r in labels] == [(False, "customer")]


def test_three_wrong_codes_hold_the_payment_for_an_analyst(client, analyst):
    body = decide(client, payment("REVIEW")).json()
    url, code = f"/v1/decisions/{body['decision_id']}/verify", body["step_up"]["simulated_code"]
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(2):
        client.post(url, json={"code": wrong}, headers=KEY)
    failed = client.post(url, json={"code": wrong}, headers=KEY).json()
    assert failed["result"] == "failed" and failed["final_decision"] == "BLOCK" and failed["case_id"]

    case = client.get(f"/ops/cases/{failed['case_id']}", headers=analyst).json()
    assert case["status"] == "open" and "3 wrong codes" in case["notes"][0]["note"]
    client.post(f"/ops/cases/{failed['case_id']}/decision", json={"action": "approve", "note": "customer called in"},
                headers=analyst)
    view = client.get(f"/v1/decisions/{body['decision_id']}", headers=KEY).json()
    assert view["status"] == "approved_by_analyst" and view["final_decision"] == "APPROVE"


def test_an_abandoned_or_expired_check_opens_a_case(client):
    abandoned = decide(client, payment("REVIEW")).json()
    result = client.post(f"/v1/decisions/{abandoned['decision_id']}/verify", json={"abandoned": True}, headers=KEY).json()
    assert result["result"] == "abandoned" and result["case_id"] and result["final_decision"] == "BLOCK"

    expired = decide(client, payment("REVIEW")).json()
    with database.SessionLocal() as s:
        query = select(database.StepUpChallenge).where(database.StepUpChallenge.decision_id == expired["decision_id"])
        challenge = s.scalar(query)
        challenge.expires_at = challenge.expires_at - timedelta(hours=1)
        s.commit()
    view = client.get(f"/v1/decisions/{expired['decision_id']}", headers=KEY).json()
    assert view["status"] == "step_up_abandoned" and view["case_id"] is not None
    assert count(database.AnalystCase) == 2


def test_only_step_ups_can_be_verified(client):
    body = decide(client, payment("ALLOW")).json()
    response = client.post(f"/v1/decisions/{body['decision_id']}/verify", json={"code": "123456"}, headers=KEY)
    assert response.status_code == 409
    assert client.post(f"/v1/decisions/{body['decision_id']}/verify", json={}, headers=KEY).status_code == 422
    assert client.post("/v1/decisions/d-missing/verify", json={"code": "123456"}, headers=KEY).status_code == 404


def test_codes_are_not_revealed_when_turned_off(client, monkeypatch):
    from fraud.service.settings import get_service_settings
    monkeypatch.setattr(get_service_settings(), "otp_reveal_code", False)
    body = decide(client, payment("REVIEW")).json()
    assert "simulated_code" not in body["step_up"]


def test_admins_manage_api_keys(client, admin, analyst):
    assert client.get("/ops/api-keys", headers=analyst).status_code == 403
    created = client.post("/ops/api-keys", json={"name": "shop-checkout", "rate_limit_per_minute": 100}, headers=admin)
    assert created.status_code == 201
    key = created.json()["api_key"]
    listed = client.get("/ops/api-keys", headers=admin).json()["clients"]
    assert {c["name"] for c in listed} == {"demo-payments-app", "shop-checkout"}
    assert all("api_key" not in c and "key_hash" not in c for c in listed)

    client_id = created.json()["id"]
    new_key = client.post(f"/ops/api-keys/{client_id}/rotate", headers=admin).json()["api_key"]
    body = payment("ALLOW")
    assert client.post("/v1/decisions", json=body, headers={"X-API-Key": key, "Idempotency-Key": "x"}).status_code == 401
    assert client.post("/v1/decisions", json=body, headers={"X-API-Key": new_key, "Idempotency-Key": "x"}).status_code == 201
    client.post(f"/ops/api-keys/{client_id}/revoke", headers=admin)
    assert client.post("/v1/decisions", json=body, headers={"X-API-Key": new_key, "Idempotency-Key": "y"}).status_code == 403
    actions = {r["action"] for r in client.get("/ops/audit", params={"action": "client."}, headers=admin).json()["rows"]}
    assert actions == {"client.create", "client.rotate_key", "client.revoke"}


def test_each_client_has_its_own_rate_limit(client, admin):
    key = client.post("/ops/api-keys", json={"name": "tiny-app", "rate_limit_per_minute": 2}, headers=admin).json()["api_key"]
    headers = {"X-API-Key": key}
    body = payment("ALLOW")
    responses = [client.post("/v1/decisions", json=body, headers={**headers, "Idempotency-Key": str(i)}) for i in range(3)]
    assert [r.status_code for r in responses] == [201, 201, 429]
    assert responses[0].headers["X-RateLimit-Remaining"] == "1" and int(responses[2].headers["Retry-After"]) >= 1
    assert decide(client, body).status_code == 201          # other clients are not affected


def test_the_openapi_document_describes_the_decisions_api(client):
    spec = client.get("/openapi.json").json()
    operation = spec["paths"]["/v1/decisions"]["post"]
    assert {"409", "429"} <= set(operation["responses"])
    assert any(p["name"] == "Idempotency-Key" for p in operation["parameters"])
    assert "APIKeyHeader" in spec["components"]["securitySchemes"]


def test_v1_holds_only_the_payment_decision_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    v1 = {(method.upper(), path) for path, ops in paths.items() if path.startswith("/v1") for method in ops}
    assert v1 == {("POST", "/v1/decisions"), ("GET", "/v1/decisions/{decision_id}"),
                  ("POST", "/v1/decisions/{decision_id}/verify")}
    elsewhere = [path for path in paths if not path.startswith(("/v1/", "/ops/"))]
    assert elsewhere == ["/health"]
