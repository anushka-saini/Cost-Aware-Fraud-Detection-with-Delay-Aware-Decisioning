"""The decision policy: hand-written rules plus the model's tiers.

A policy is a plain dict (loaded from configs/service/decision_policy.yaml or
stored in the database):

    {"costs": {...}, "lists": {"blocked_recipients": [...]}, "rules": [...]}

Each rule has an id, a description, an action (BLOCK or STEP_UP), an
``enabled`` flag and a condition. Conditions are data, never code: a list of
``{field, op, value}`` tests joined by ``all`` or ``any``. A value written
``"@name"`` refers to one of the policy's lists.

How a decision is made:

1. Every enabled rule is checked; all matches are reported.
2. The model's tier is mapped to a decision: ALLOW -> APPROVE,
   REVIEW -> STEP_UP, BLOCK -> BLOCK.
3. The strictest of the rule actions and the model's decision wins, so a
   rule can only make a decision stricter.
"""

from pathlib import Path

import yaml

from fraud.config import PROJECT_ROOT

DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "service" / "decision_policy.yaml"

DECISIONS = ("APPROVE", "STEP_UP", "BLOCK")
STRICTNESS = {d: i for i, d in enumerate(DECISIONS)}
RULE_ACTIONS = ("STEP_UP", "BLOCK")
TIER_TO_DECISION = {"ALLOW": "APPROVE", "REVIEW": "STEP_UP", "BLOCK": "BLOCK"}

# What a rule can look at, with its kind. Built by transaction_facts below.
FIELDS = {
    "type": "text",
    "amount": "number",
    "sender": "text",
    "recipient": "text",
    "sender_balance_before": "number",
    "sender_balance_after": "number",
    "recipient_balance_before": "number",
    "recipient_balance_after": "number",
    "recipient_is_new": "bool",                    # the service has never seen a payment to this recipient
    "recipient_payments_last_24h": "number",
    "recipient_payments_last_7d": "number",
    "drains_whole_balance": "bool",                # the amount is the sender's whole balance
    "hour_of_day": "number",
}
OPERATORS = ("==", "!=", ">", ">=", "<", "<=", "in", "not_in")
COST_KEYS = ("missed_fraud", "false_block", "step_up")


class PolicyError(ValueError):
    """The policy does not have the expected shape."""


def load_default_policy(path: Path | None = None) -> dict:
    policy = yaml.safe_load(Path(path or DEFAULT_POLICY_PATH).read_text(encoding="utf-8"))
    validate_policy(policy)
    return policy


def transaction_facts(txn: dict, features: dict) -> dict:
    """The fields rules can test, from a raw transaction and its computed features."""
    amount = float(txn["amount"])
    sender_before = float(txn["oldbalanceOrg"])
    return {
        "type": txn["type"],
        "amount": amount,
        "sender": txn.get("nameOrig") or "",
        "recipient": txn["nameDest"],
        "sender_balance_before": sender_before,
        "sender_balance_after": float(txn["newbalanceOrig"]),
        "recipient_balance_before": float(txn["oldbalanceDest"]),
        "recipient_balance_after": float(txn["newbalanceDest"]),
        "recipient_is_new": bool(features.get("destination_is_first_transaction", 0)),
        "recipient_payments_last_24h": float(features.get("destination_transactions_last_24h", 0)),
        "recipient_payments_last_7d": float(features.get("destination_transactions_last_7d", 0)),
        "drains_whole_balance": amount > 0 and abs(amount - sender_before) < 0.005,
        "hour_of_day": int(txn["step"]) % 24,
    }


def _check_test(test: dict, lists: dict, where: str):
    if not isinstance(test, dict) or set(test) != {"field", "op", "value"}:
        raise PolicyError(f"{where}: each test needs exactly field, op and value")
    field, op, value = test["field"], test["op"], test["value"]
    if field not in FIELDS:
        raise PolicyError(f"{where}: unknown field {field!r}; known fields: {sorted(FIELDS)}")
    if op not in OPERATORS:
        raise PolicyError(f"{where}: unknown operator {op!r}; use one of {list(OPERATORS)}")
    if isinstance(value, str) and value.startswith("@"):
        if value[1:] not in lists:
            raise PolicyError(f"{where}: refers to a list {value[1:]!r} that the policy does not define")
        if op not in ("in", "not_in"):
            raise PolicyError(f"{where}: a list can only be used with 'in' or 'not_in'")
        return
    kind = FIELDS[field]
    if op in ("in", "not_in"):
        if not isinstance(value, list):
            raise PolicyError(f"{where}: '{op}' needs a list of values")
        return
    if kind == "number" and (isinstance(value, bool) or not isinstance(value, int | float)):
        raise PolicyError(f"{where}: {field} is a number, so the value must be a number")
    if kind == "bool" and not isinstance(value, bool):
        raise PolicyError(f"{where}: {field} is true or false, so the value must be true or false")
    if kind in ("bool", "text") and op not in ("==", "!="):
        raise PolicyError(f"{where}: {field} can only be compared with == or !=")


def validate_policy(policy: dict) -> None:
    """Raise PolicyError with a readable message if the policy is malformed."""
    if not isinstance(policy, dict):
        raise PolicyError("the policy must be a mapping with costs, lists and rules")
    costs = policy.get("costs") or {}
    for key in COST_KEYS:
        if key not in costs:
            raise PolicyError(f"costs.{key} is missing")
    if costs["missed_fraud"] != "amount":
        raise PolicyError("costs.missed_fraud must be 'amount' (a missed fraud costs its amount)")
    for key in ("false_block", "step_up"):
        if isinstance(costs[key], bool) or not isinstance(costs[key], int | float) or costs[key] <= 0:
            raise PolicyError(f"costs.{key} must be a positive number")
    lists = policy.get("lists") or {}
    if not isinstance(lists, dict) or not all(isinstance(v, list) for v in lists.values()):
        raise PolicyError("lists must map each list name to a list of values")
    rules = policy.get("rules")
    if not isinstance(rules, list):
        raise PolicyError("rules must be a list")
    seen = set()
    for i, rule in enumerate(rules):
        where = f"rule {rule.get('id', i + 1) if isinstance(rule, dict) else i + 1}"
        if not isinstance(rule, dict):
            raise PolicyError(f"{where}: must be a mapping")
        missing = {"id", "description", "action", "when"} - set(rule)
        if missing:
            raise PolicyError(f"{where}: missing {sorted(missing)}")
        if rule["id"] in seen:
            raise PolicyError(f"{where}: the id is used twice")
        seen.add(rule["id"])
        if rule["action"] not in RULE_ACTIONS:
            raise PolicyError(f"{where}: action must be one of {list(RULE_ACTIONS)}")
        if not isinstance(rule.get("enabled", True), bool):
            raise PolicyError(f"{where}: enabled must be true or false")
        when = rule["when"]
        if not isinstance(when, dict) or len(when) != 1 or next(iter(when)) not in ("all", "any"):
            raise PolicyError(f"{where}: 'when' must have exactly one of 'all' or 'any'")
        tests = next(iter(when.values()))
        if not isinstance(tests, list) or not tests:
            raise PolicyError(f"{where}: 'when' needs at least one test")
        for test in tests:
            _check_test(test, lists, where)


def _holds(test: dict, facts: dict, lists: dict) -> bool:
    actual, op, value = facts[test["field"]], test["op"], test["value"]
    if isinstance(value, str) and value.startswith("@"):
        value = lists[value[1:]]
    if op == "in":
        return actual in value
    if op == "not_in":
        return actual not in value
    if op == "==":
        return actual == value
    if op == "!=":
        return actual != value
    if op == ">":
        return actual > value
    if op == ">=":
        return actual >= value
    if op == "<":
        return actual < value
    return actual <= value


def matching_rules(policy: dict, facts: dict) -> list[dict]:
    """The enabled rules this transaction matches, in policy order."""
    lists = policy.get("lists") or {}
    hits = []
    for rule in policy["rules"]:
        if not rule.get("enabled", True):
            continue
        join, tests = next(iter(rule["when"].items()))
        results = (_holds(t, facts, lists) for t in tests)
        matched = all(results) if join == "all" else any(results)
        if matched:
            hits.append({"rule_id": rule["id"], "action": rule["action"], "description": rule["description"]})
    return hits


def combine(model_tier: str, rule_hits: list[dict]) -> str:
    """The strictest of the model's decision and every matched rule's action."""
    candidates = [TIER_TO_DECISION[model_tier], *(h["action"] for h in rule_hits)]
    return max(candidates, key=STRICTNESS.__getitem__)


def decision_cost(decisions, is_fraud, amounts, costs: dict) -> float:
    """The cost of a set of decisions on labelled payments (numpy arrays).

    An approved fraud costs its amount, a blocked legitimate payment costs
    ``false_block`` and every step-up costs ``step_up``."""
    approved_fraud = (decisions == "APPROVE") & is_fraud
    blocked_legitimate = (decisions == "BLOCK") & ~is_fraud
    stepped_up = decisions == "STEP_UP"
    fraud_loss = amounts[approved_fraud].sum()
    block_cost = costs["false_block"] * blocked_legitimate.sum()
    step_up_cost = costs["step_up"] * stepped_up.sum()
    return float(fraud_loss + block_cost + step_up_cost)


def decide(policy: dict, model_tier: str, facts: dict) -> tuple[str, list[dict]]:
    hits = matching_rules(policy, facts)
    return combine(model_tier, hits), hits
