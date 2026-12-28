"""The rule engine on its own: policy checks, matching and how rules combine with the model's tier."""

import copy

import pytest

from fraud.service.decision_rules import (
    PolicyError,
    combine,
    decide,
    load_default_policy,
    matching_rules,
    transaction_facts,
    validate_policy,
)

TXN = {"step": 345, "type": "TRANSFER", "amount": 2_000_000.0, "nameOrig": "C_A", "nameDest": "C_B",
       "oldbalanceOrg": 2_000_000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
NEW_RECIPIENT = {"destination_is_first_transaction": 1, "destination_transactions_last_24h": 0}


def policy(**changes):
    p = load_default_policy()
    for rule in p["rules"]:
        if rule["id"] in changes:
            rule["enabled"] = changes[rule["id"]]
    return p


def test_the_starting_policy_is_valid_and_has_the_documented_rules():
    p = load_default_policy()
    assert [r["id"] for r in p["rules"]] == ["blocked_recipient", "blocked_sender", "over_single_payment_limit",
                                             "large_transfer_to_new_recipient", "whole_balance_drained"]
    assert p["costs"] == {"missed_fraud": "amount", "false_block": 5, "step_up": 1}


def test_facts_describe_the_payment():
    facts = transaction_facts(TXN, NEW_RECIPIENT)
    assert facts["recipient_is_new"] is True and facts["drains_whole_balance"] is True
    assert facts["hour_of_day"] == 345 % 24 and facts["sender"] == "C_A" and facts["recipient"] == "C_B"
    assert transaction_facts({**TXN, "oldbalanceOrg": 3_000_000.0}, {})["drains_whole_balance"] is False


def test_disabled_rules_never_match():
    facts = transaction_facts(TXN, NEW_RECIPIENT)
    assert [h["rule_id"] for h in matching_rules(policy(), facts)] == ["large_transfer_to_new_recipient"]
    both = matching_rules(policy(whole_balance_drained=True), facts)
    assert [h["rule_id"] for h in both] == ["large_transfer_to_new_recipient", "whole_balance_drained"]


def test_lists_are_looked_up_by_name():
    p = policy()
    p["lists"]["blocked_recipients"] = ["C_B"]
    hits = matching_rules(p, transaction_facts({**TXN, "amount": 10.0}, {}))
    assert [(h["rule_id"], h["action"]) for h in hits] == [("blocked_recipient", "BLOCK")]


def test_any_needs_only_one_test_to_hold():
    p = policy()
    p["rules"] = [{"id": "night_or_big", "description": "x", "action": "STEP_UP",
                   "when": {"any": [{"field": "hour_of_day", "op": "<", "value": 5},
                                    {"field": "amount", "op": ">=", "value": 5_000_000}]}}]
    assert matching_rules(p, transaction_facts({**TXN, "step": 2}, {}))
    assert not matching_rules(p, transaction_facts({**TXN, "step": 12}, {}))


@pytest.mark.parametrize(("tier", "actions", "expected"), [
    ("ALLOW", [], "APPROVE"),
    ("REVIEW", [], "STEP_UP"),
    ("BLOCK", [], "BLOCK"),
    ("ALLOW", ["STEP_UP"], "STEP_UP"),
    ("ALLOW", ["BLOCK", "STEP_UP"], "BLOCK"),
    ("BLOCK", ["STEP_UP"], "BLOCK"),          # a rule never weakens the model's decision
])
def test_the_strictest_answer_wins(tier, actions, expected):
    assert combine(tier, [{"action": a} for a in actions]) == expected


def test_decide_returns_the_decision_and_the_hits():
    decision, hits = decide(policy(), "ALLOW", transaction_facts(TXN, NEW_RECIPIENT))
    assert decision == "STEP_UP" and hits[0]["description"].startswith("A transfer or cash-out")


@pytest.mark.parametrize(("change", "message"), [
    (lambda p: p["rules"][0].update(action="APPROVE"), "action must be one of"),
    (lambda p: p["rules"][0]["when"]["all"][0].update(field="balance"), "unknown field"),
    (lambda p: p["rules"][2]["when"]["all"][0].update(op="~"), "unknown operator"),
    (lambda p: p["rules"][2]["when"]["all"][0].update(value="lots"), "must be a number"),
    (lambda p: p["rules"][0]["when"]["all"][0].update(value="@nowhere"), "does not define"),
    (lambda p: p["rules"][3]["when"]["all"][2].update(op=">"), "can only be compared with"),
    (lambda p: p["rules"].append(copy.deepcopy(p["rules"][0])), "used twice"),
    (lambda p: p["rules"][0].update(when={"all": []}), "at least one test"),
    (lambda p: p["costs"].update(false_block=-1), "positive number"),
    (lambda p: p["costs"].update(missed_fraud=10), "must be 'amount'"),
    (lambda p: p["rules"][0]["when"]["all"][0].update(extra=1), "exactly field, op and value"),
])
def test_malformed_policies_are_refused_with_a_reason(change, message):
    p = load_default_policy()
    change(p)
    with pytest.raises(PolicyError, match=message):
        validate_policy(p)
