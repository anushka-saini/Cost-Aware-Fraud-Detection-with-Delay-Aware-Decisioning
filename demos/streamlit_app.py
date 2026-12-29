"""Backup demo: one scoring form in Streamlit, kept as a fallback for the React dashboard.

It sends a raw transaction to POST /ops/score and shows the ALLOW / REVIEW /
BLOCK decision with a probability gauge. Start the API first, then, from the
project root:

    uvicorn fraud.service.app:app --port 8000
    streamlit run demos/streamlit_app.py

Set FRAUD_API_URL to use an API somewhere else (for example the Render address).
"""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 127.0.0.1 rather than localhost: on Windows "localhost" tries IPv6 first,
# which adds about two seconds to every request.
API_BASE = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
SCORE_URL = f"{API_BASE}/ops/score"
CHOICE_URL = f"{API_BASE}/ops/customer-choices"
DEMO_SAMPLE_PATH = PROJECT_ROOT / "data" / "demo" / "demo_sample.csv"
SCENARIOS_PATH = PROJECT_ROOT / "api" / "data" / "scenarios.json"

TYPES = ["CASH_OUT", "CASH_IN", "DEBIT", "PAYMENT", "TRANSFER"]
TRANSACTION_FIELDS = ["step", "type", "amount", "nameOrig", "nameDest", "oldbalanceOrg", "newbalanceOrig",
                      "oldbalanceDest", "newbalanceDest"]
DEFAULTS = {"step": 300, "type": "CASH_OUT", "amount": 5000.0, "nameOrig": "C_demo_sender",
            "nameDest": "C_demo_recipient", "oldbalanceOrg": 5000.0, "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0, "newbalanceDest": 5000.0}
TIER_STYLE = {"ALLOW": "allow", "REVIEW": "review", "BLOCK": "block"}

STYLE = """
<style>
    .title-text { font-size: 2.1rem; font-weight: 700; color: #fafafa; margin-bottom: 0.1rem; }
    .subtitle-text { font-size: 0.95rem; color: #9aa0a6; margin-bottom: 1.6rem; }
    .decision-banner { padding: 2.2rem 1rem; border-radius: 16px; text-align: center; margin: 1.2rem 0 1.6rem 0;
                       border: 2px solid rgba(255,255,255,0.08); }
    .decision-label { font-size: 2.6rem; font-weight: 800; letter-spacing: 2px; margin: 0; }
    .decision-sub { font-size: 1rem; color: rgba(255,255,255,0.75); margin-top: 0.4rem; }
    .allow { background: linear-gradient(135deg, #0f3d2e, #12291f); }
    .allow .decision-label { color: #4ade80; }
    .review { background: linear-gradient(135deg, #4d3b0a, #2b2408); }
    .review .decision-label { color: #fbbf24; }
    .block { background: linear-gradient(135deg, #4a1414, #2b0d0d); }
    .block .decision-label { color: #f87171; }
    .stButton>button { width: 100%; border-radius: 10px; height: 3rem; font-weight: 600; font-size: 1.05rem; }
</style>
"""


def _transaction(record: dict) -> dict:
    """The fields /ops/score takes, with numbers as numbers."""
    txn = {field: record[field] for field in TRANSACTION_FIELDS}
    txn["step"] = int(txn["step"])
    for field in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        txn[field] = float(txn[field])
    return txn


@st.cache_data
def load_presets() -> dict:
    """The same five real held-out transactions as the dashboard's Explainability
    page, picked by fixed rules in scripts/explainability.py (two of them are the
    model's mistakes or near-mistakes, on purpose)."""
    if not SCENARIOS_PATH.is_file():
        return {}
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))["scenarios"]
    return {s["title"]: {"transaction": _transaction(s["transaction"]), "actual_fraud": int(s["actual_fraud"]),
                         "rule": s["rule"]}
            for s in scenarios}


@st.cache_data
def load_demo_sample() -> pd.DataFrame | None:
    return pd.read_csv(DEMO_SAMPLE_PATH) if DEMO_SAMPLE_PATH.is_file() else None


def use(transaction: dict, actual_fraud: int | None) -> None:
    st.session_state.form_values = transaction
    st.session_state.ground_truth = actual_fraud
    st.session_state.last_result = None
    st.session_state.decision_made = None


def record_choice(proceeded: bool) -> None:
    body = {"assessment_id": st.session_state.last_result["assessment_id"], "user_proceeded": proceeded}
    try:
        requests.post(CHOICE_URL, json=body, timeout=5)
    except requests.exceptions.RequestException:
        pass        # a logging failure should not stop the choice from showing
    st.session_state.decision_made = proceeded
    st.rerun()


def show_scenario_buttons(presets: dict, demo_df: pd.DataFrame | None) -> None:
    st.markdown("#### Quick scenarios")
    st.caption("Real transactions from the held-out days (14 to 16), each picked by a fixed rule. "
               "Two are cases the model gets wrong or nearly wrong.")
    buttons = [*presets, "Random real transaction"]
    for start in range(0, len(buttons), 3):
        for column, name in zip(st.columns(3), buttons[start:start + 3], strict=False):   # the last row may be short
            with column:
                if name in presets:
                    preset = presets[name]
                    if st.button(name, width="stretch", help=f"Picked as {preset['rule']}"):
                        use(preset["transaction"], preset["actual_fraud"])
                        st.rerun()
                elif st.button(name, width="stretch", disabled=demo_df is None):
                    row = demo_df.sample(1).iloc[0]
                    use(_transaction(row.to_dict()), int(row["actual_fraud"]))
                    st.rerun()
    if not presets:
        st.warning(f"{SCENARIOS_PATH} not found. Run `python scripts/explainability.py` to create the scenarios.")
    if demo_df is None:
        st.warning(f"{DEMO_SAMPLE_PATH} not found, so the random button is off. "
                   "Run `python scripts/make_demo_sample.py` to create it.")


def transaction_form(values: dict) -> dict | None:
    """The form; returns the transaction when it is submitted."""
    with st.form("transaction"):
        st.markdown("#### Transaction")
        left, right = st.columns(2)
        with left:
            txn_type = st.selectbox("Type", TYPES, index=TYPES.index(values["type"]))
            amount = st.number_input("Amount", min_value=0.0, value=values["amount"], step=100.0)
            clock_help = "PaySim's clock: hours since the start of the simulation. The model uses the time of day."
            step = st.number_input("Hour index (step)", min_value=0, value=values["step"], step=1, help=clock_help)
            name_orig = st.text_input("Sender", value=values["nameOrig"])
            name_dest = st.text_input("Recipient", value=values["nameDest"],
                                      help="The service looks up this recipient's earlier transactions.")
        with right:
            old_orig = st.number_input("Sender balance before", value=values["oldbalanceOrg"], step=100.0)
            new_orig = st.number_input("Sender balance after", value=values["newbalanceOrig"], step=100.0)
            old_dest = st.number_input("Recipient balance before", value=values["oldbalanceDest"], step=100.0)
            new_dest = st.number_input("Recipient balance after", value=values["newbalanceDest"], step=100.0)
        if not st.form_submit_button("Score transaction"):
            return None
    return {"step": int(step), "type": txn_type, "amount": amount, "nameOrig": name_orig, "nameDest": name_dest,
            "oldbalanceOrg": old_orig, "newbalanceOrig": new_orig, "oldbalanceDest": old_dest, "newbalanceDest": new_dest}


def score(transaction: dict) -> None:
    try:
        response = requests.post(SCORE_URL, json=transaction, timeout=10)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        st.error(f"Could not reach the API at {API_BASE}. Start it from the project root with "
                 "`uvicorn fraud.service.app:app --port 8000`.")
        return
    except requests.exceptions.RequestException as error:
        st.error(f"The API request failed: {error}")
        return
    st.session_state.last_result = response.json()
    st.session_state.decision_made = None


def show_truth(tier: str) -> None:
    truth = st.session_state.ground_truth
    if truth is None:
        return
    if truth == 1:
        if tier == "ALLOW":
            st.error("This was fraud and the model allowed it: a miss.")
        else:
            st.success(f"This was fraud and the model chose {tier}.")
    elif tier == "ALLOW":
        st.success("Legitimate, and the model allowed it.")
    elif tier == "REVIEW":
        st.warning("Legitimate, but sent to review: a false alarm that costs one review.")
    else:
        st.error("Legitimate, but blocked: a wrongful block.")


def show_customer_choice(tier: str, reasons: list[str]) -> None:
    """Like a real payment authorisation: the system advises, the customer
    makes the final call, and the choice is logged for monitoring."""
    made = st.session_state.decision_made
    if made is True:
        st.success("You chose to proceed anyway. The choice has been logged.")
        return
    if made is False:
        st.info("Transaction cancelled. The choice has been logged.")
        return
    if tier == "ALLOW":
        st.caption("No review needed: the transaction goes ahead.")
        return
    if reasons:
        st.markdown("**Why this was flagged:**")
        for reason in reasons:
            st.markdown(f"- {reason.capitalize()}")
    else:
        st.markdown("*No single factor stood out; the combination produced this score.*")
    st.markdown("##### This transaction has not gone through yet. What would you like to do?")
    cancel, proceed = st.columns(2)
    with cancel:
        if st.button("Cancel transaction", width="stretch"):
            record_choice(False)
    with proceed:
        if st.button("Proceed anyway", width="stretch"):
            record_choice(True)


def show_gauge(probability: float, t_review: float, t_block: float) -> None:
    bands = [
        {"range": [0, t_review * 100], "color": "#12291f"},
        {"range": [t_review * 100, t_block * 100], "color": "#2b2408"},
        {"range": [t_block * 100, 100], "color": "#2b0d0d"},
    ]
    figure = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 36}},
        title={"text": "Fraud probability", "font": {"size": 16}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 1},
               "bar": {"color": "#60a5fa", "thickness": 0.3},
               "steps": bands,
               "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.85, "value": probability * 100}},
    ))
    figure.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)",
                         font={"color": "#fafafa"})
    st.plotly_chart(figure, width="stretch")


def show_result(result: dict) -> None:
    probability = result["fraud_probability"]
    tier = result["tier"]
    thresholds = result["thresholds_used"]
    st.markdown(f"""
    <div class="decision-banner {TIER_STYLE[tier]}">
        <p class="decision-label">{tier}</p>
        <p class="decision-sub">Fraud probability: {probability:.4%} · model {result["model"]["version"]}</p>
    </div>
    """, unsafe_allow_html=True)
    show_truth(tier)
    show_customer_choice(tier, result.get("reasons", []))
    show_gauge(probability, thresholds["t_review"], thresholds["t_block"])
    with st.expander("Raw API response"):
        st.json(result)


def main() -> None:
    st.set_page_config(page_title="Cost-Aware Fraud Detection", layout="centered")
    st.session_state.setdefault("form_values", dict(DEFAULTS))
    st.session_state.setdefault("ground_truth", None)        # None for a typed-in transaction, else 0 or 1
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("decision_made", None)       # None until the customer picks

    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown('<p class="title-text">Cost-Aware Fraud Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-text">Three-tier decisions on PaySim transactions: calibrated scores and '
                'cost-based thresholds</p>', unsafe_allow_html=True)

    show_scenario_buttons(load_presets(), load_demo_sample())
    truth = st.session_state.ground_truth
    if truth is not None:
        label = "fraud" if truth == 1 else "legitimate"
        st.info(f"Ground truth for this transaction: **{label}** (from the held-out data; the model does not see it)")
    st.markdown("---")

    submitted = transaction_form(st.session_state.form_values)
    if submitted is not None:
        score(submitted)
    if st.session_state.last_result is not None:
        show_result(st.session_state.last_result)
    st.caption("Each scored transaction is added to the recipient's history, so scoring the same one twice can "
               "give a different answer.")


main()
