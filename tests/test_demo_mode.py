"""Public demo mode: no admin action may change production, and visitors'
work is cleared once a day (fraud/service/demo.py)."""

from datetime import timedelta

import pytest
from sqlalchemy import func, select

from fraud.service import core, demo
from fraud.service import db as database
from fraud.service.settings import get_service_settings

VISITOR_TABLES = [database.Transaction, database.Assessment, database.AnalystCase, database.CaseNote,
                  database.Decision, database.FeedbackLabel]


@pytest.fixture
def demo_on(client, monkeypatch):
    monkeypatch.setattr(get_service_settings(), "demo_mode", True)
    monkeypatch.setattr(demo, "_checked_at", 0.0)
    return client


def count(session, table) -> int:
    return session.scalar(select(func.count()).select_from(table))


def add_visitor_work():
    """One replayed transaction sent to review, with a note, a decision and the label it produced."""
    with database.SessionLocal() as s:
        t = database.Transaction(step=340, type="TRANSFER", amount=10.0, name_dest="C1", source="stream")
        s.add(t)
        s.flush()
        a = database.Assessment(id="a-visitor", transaction_id=t.id, model_name="fraud_scorer", model_version="v3",
                                amount=10.0, raw_score=0.1, fraud_probability=0.01, tier="REVIEW",
                                t_review=0.0003, t_block=0.71)
        s.add(a)
        s.flush()
        case = database.AnalystCase(assessment_id=a.id, amount=10.0, fraud_probability=0.01)
        s.add(case)
        s.flush()
        s.add(database.CaseNote(case_id=case.id, author="analyst", note="looks fine"))
        s.add(database.Decision(assessment_id=a.id, actor="analyst", actor_role="analyst", action="approve"))
        s.add(database.FeedbackLabel(transaction_id=str(t.id), is_fraud=0, source="analyst",
                                     transaction_step=340, decided_step=340))
        s.add(database.AuditLog(actor="analyst", role="analyst", action="case.approve", entity_type="case",
                                entity_id=str(case.id)))
        s.commit()


def test_demo_refuses_model_switch_and_only_logs_proposals(demo_on, admin):
    scorer = core.get_scorer()
    before = (scorer.version, scorer.t_review, scorer.t_block)

    response = demo_on.post("/ops/models/rollback", json={"reason": "a visitor tries"}, headers=admin)
    assert response.status_code == 403

    proposal = {"t_review": 0.01, "t_block": 0.5, "cost_false_block": 5, "cost_review": 1, "split": "eval_2",
                "rationale": "a visitor's idea"}
    response = demo_on.post("/ops/thresholds/proposals", json=proposal, headers=admin)
    assert response.status_code == 200
    assert response.json()["applied"] is False

    scorer = core.get_scorer()
    assert (scorer.version, scorer.t_review, scorer.t_block) == before
    logged = demo_on.get("/ops/audit", params={"action": "thresholds.propose"}, headers=admin).json()
    assert logged["total"] == 1


def test_first_check_only_starts_the_clock(demo_on):
    add_visitor_work()
    with database.SessionLocal() as s:
        assert demo.reset_if_due(s) is False
        assert demo.last_reset(s) is not None
        assert all(count(s, table) == 1 for table in VISITOR_TABLES)


def test_visitor_work_is_cleared_after_a_day(demo_on):
    with database.SessionLocal() as s:
        demo.reset_if_due(s)                               # starts the clock
        started = demo.last_reset(s)
        users = count(s, database.User)
        versions = count(s, database.ModelVersion)
        reports = count(s, database.DriftReport)
    add_visitor_work()

    with database.SessionLocal() as s:
        assert demo.reset_if_due(s, started + timedelta(hours=23)) is False
        assert all(count(s, table) == 1 for table in VISITOR_TABLES)

        assert demo.reset_if_due(s, started + timedelta(hours=25)) is True
        assert all(count(s, table) == 0 for table in VISITOR_TABLES)
        # the audit log keeps only the new reset entry
        entries = s.scalars(select(database.AuditLog)).all()
        assert [e.action for e in entries] == [demo.RESET_ACTION]
        assert entries[0].detail["removed"]["analyst_cases"] == 1
        # what is not visitors' work stays
        assert (count(s, database.User), count(s, database.ModelVersion), count(s, database.DriftReport)) == \
               (users, versions, reports)



def test_the_reset_clears_decisions_and_restores_the_starting_policy(demo_on, admin, approver):
    from fraud.service.settings import DEMO_API_KEY
    with database.SessionLocal() as s:
        demo.reset_if_due(s)
        started = demo.last_reset(s)
    policy = demo_on.get("/ops/policy", headers=admin).json()["active"]["policy"]
    policy["lists"]["blocked_recipients"] = ["C_VISITOR"]
    version = demo_on.post("/ops/policy/proposals", json={"policy": policy, "summary": "a visitor's rule"},
                           headers=admin).json()["version"]
    # Visitors cannot put a policy in force, so the approval is made with demo mode off.
    get_service_settings().demo_mode = False
    demo_on.post(f"/ops/policy/proposals/{version}/approve", json={"note": "approved"}, headers=approver)
    get_service_settings().demo_mode = True
    txn = {"step": 350, "type": "PAYMENT", "amount": 10.0, "nameDest": "C_VISITOR", "oldbalanceOrg": 100.0,
           "newbalanceOrig": 90.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    assert demo_on.post("/v1/decisions", json={"transaction": txn},
                        headers={"X-API-Key": DEMO_API_KEY, "Idempotency-Key": "v1"}).json()["decision"] == "BLOCK"

    with database.SessionLocal() as s:
        assert demo.reset_if_due(s, started + timedelta(hours=25)) is True
        assert count(s, database.PaymentDecision) == 0 and count(s, database.StepUpChallenge) == 0
        assert [(v.id, v.status) for v in s.scalars(select(database.PolicyVersion))] == [(1, "active")]
        assert count(s, database.ApiClient) == 1                  # the demo app's key keeps working
    assert demo_on.get("/ops/policy", headers=admin).json()["active"]["version"] == 1


def test_api_keys_cannot_be_changed_in_the_demo(demo_on, admin):
    assert demo_on.post("/ops/api-keys", json={"name": "visitor-app"}, headers=admin).status_code == 403
    assert demo_on.post("/ops/api-keys/1/revoke", headers=admin).status_code == 403
    assert demo_on.post("/ops/api-keys/1/rotate", headers=admin).status_code == 403


def test_visitors_can_propose_a_policy_but_not_put_one_in_force(demo_on, admin, approver):
    policy = demo_on.get("/ops/policy", headers=admin).json()["active"]["policy"]
    policy["lists"]["blocked_recipients"] = ["C_VISITOR"]
    proposed = demo_on.post("/ops/policy/proposals", json={"policy": policy, "summary": "a visitor's rule"},
                            headers=admin)
    assert proposed.status_code == 201
    version = proposed.json()["version"]

    approved = demo_on.post(f"/ops/policy/proposals/{version}/approve", json={"note": "fine"}, headers=approver)
    assert approved.status_code == 403
    restored = demo_on.post("/ops/policy/rollback", json={"version": 1, "reason": "a visitor tries"}, headers=admin)
    assert restored.status_code == 403
    rejected = demo_on.post(f"/ops/policy/proposals/{version}/reject", json={"note": "not now"}, headers=approver)
    assert rejected.status_code == 200

    state = demo_on.get("/ops/policy", headers=admin).json()
    assert state["active"]["version"] == 1
    assert state["pending"] == []


def test_the_replay_is_capped_in_speed_and_in_open_streams(demo_on, analyst, tmp_path, monkeypatch):
    from fraud.service.routers import replay_feed

    replay = tmp_path / "replay.csv"
    replay.write_text(
        "step,type,nameOrig,nameDest,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest,actual_fraud\n"
        "340,PAYMENT,C1,M1,12.5,5000,4987.5,0,0,0\n", encoding="utf-8")
    original = replay_feed.load_replay
    monkeypatch.setattr(replay_feed, "load_replay", lambda path=None: original(replay))
    monkeypatch.setattr(get_service_settings(), "replay_max_speed", 20.0)
    monkeypatch.setattr(get_service_settings(), "replay_max_streams", 1)
    token = analyst["Authorization"].split()[1]

    with demo_on.websocket_connect(f"/ops/stream?token={token}&speed=60&restart=true") as ws:
        assert ws.receive_json()["speed"] == 20.0
        with demo_on.websocket_connect(f"/ops/stream?token={token}&restart=true") as second:
            assert second.receive_json() == {"event": "error", "detail": replay_feed.BUSY}
        assert ws.receive_json()["event"] == "transaction"
        assert ws.receive_json() == {"event": "end", "sent": 1}

    # The finished replay no longer counts, so the next one may start.
    with demo_on.websocket_connect(f"/ops/stream?token={token}&restart=true") as ws:
        assert ws.receive_json()["event"] == "start"

def test_no_reset_outside_demo_mode(client):
    assert get_service_settings().demo_mode is False
    add_visitor_work()
    with database.SessionLocal() as s:
        assert demo.reset_if_due(s) is False
        assert demo.last_reset(s) is None
        assert count(s, database.AnalystCase) == 1


def test_status_shows_the_reset_schedule_in_demo(demo_on):
    body = demo_on.get("/ops/status").json()            # the first request also starts the clock
    reset = body["demo_reset"]
    assert reset["every_hours"] == get_service_settings().demo_reset_hours
    assert reset["last_reset_at"] and reset["next_reset_at"]


def test_status_has_no_reset_schedule_outside_demo(client):
    assert client.get("/ops/status").json()["demo_reset"] is None
