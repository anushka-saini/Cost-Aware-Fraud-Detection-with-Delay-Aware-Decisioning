"""The project's published results, for the dashboard: /ops/results."""

import json

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from fraud.config import PROJECT_ROOT
from fraud.results import load_metrics
from fraud.service.core import get_scorer
from fraud.service.db import User
from fraud.service.security import any_user

router = APIRouter(prefix="/ops/results", tags=["results"])

VALIDATION_METRICS_PATH = PROJECT_ROOT / "models" / "legacy" / "validation_metrics.json"
DEMO_SAMPLE_PATH = PROJECT_ROOT / "data" / "demo" / "demo_sample.csv"
SCENARIOS_PATH = PROJECT_ROOT / "api" / "data" / "scenarios.json"


@router.get("/metrics")
def results_metrics(sections: str | None = Query(default=None, description="Comma-separated section names")):
    """results/metrics.json: every reported number with the script that produced it."""
    metrics = load_metrics()
    if sections:
        wanted = [s.strip() for s in sections.split(",")]
        return {k: metrics[k] for k in wanted if k in metrics}
    return {"sections": sorted(metrics)}


@router.get("/summary")
def results_summary(user: User = Depends(any_user)):
    """Old-versus-honest model comparison and the supporting experiments."""
    from fraud.reporting import build_summary

    protocol = get_scorer().bundle.get("protocol") or {}
    return build_summary(deployed_family=protocol.get("family", "lightgbm"))


@router.get("/model_comparison")
def results_final_model(user: User = Depends(any_user)):
    """Model v3: leaderboard, calibration and threshold choices, held-out result and curves, for the Model lab page."""
    from fraud.reporting import build_final_model_summary

    return build_final_model_summary()


@router.get("/compare")
def results_compare(user: User = Depends(any_user)):
    """PaySim v3, IEEE-CIS v1 and IEEE-CIS v2 on their test days, for the Results page (summary numbers only)."""
    from fraud.reporting import build_results_comparison

    return build_results_comparison()


@router.get("/datasets/ieee_cis/v2")
def ieee_cis_v2_results(user: User = Depends(any_user)):
    """IEEE-CIS model v2's recorded results (summary numbers only), for its Overview, Model lab and Monitoring."""
    from fraud.reporting import build_ieee_cis_v2_summary

    return build_ieee_cis_v2_summary()


@router.get("/datasets/{dataset}")
def dataset_results(dataset: str, user: User = Depends(any_user)):
    """A second dataset's results (summary numbers only), for the Model lab's IEEE-CIS tab."""
    from fraud.reporting import STUDY_DATASETS, build_dataset_summary

    if dataset not in STUDY_DATASETS:
        raise HTTPException(404, f"No study results for {dataset!r}. Available: {sorted(STUDY_DATASETS)}")
    return build_dataset_summary(dataset)


@router.get("/explainability")
def explainability(user: User = Depends(any_user)):
    """What the deployed model pays attention to overall, the guided demo
    scenarios (real held-out transactions) and where model v3 catches fraud by
    type and amount. Built by scripts/explainability.py and
    scripts/breakdown_by_type_and_amount.py."""
    metrics = load_metrics()
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8")) if SCENARIOS_PATH.is_file() else None
    return {
        "global": metrics.get("explainability"),
        "breakdown": metrics.get("breakdown_by_type_and_amount"),
        "scenarios": scenarios["scenarios"] if scenarios else [],
        "scenarios_source": scenarios["_source"] if scenarios else None,
    }


@router.get("/validation-metrics")
def validation_metrics():
    """Figures from the original notebooks (models/legacy/), kept for the record."""
    if not VALIDATION_METRICS_PATH.is_file():
        raise HTTPException(404, "models/legacy/validation_metrics.json is not present")
    return json.loads(VALIDATION_METRICS_PATH.read_text(encoding="utf-8"))


@router.get("/demo-sample")
def demo_sample():
    """One random held-out transaction from data/demo/demo_sample.csv, with its label."""
    if not DEMO_SAMPLE_PATH.is_file():
        raise HTTPException(404, "data/demo/demo_sample.csv is not present")
    row = pd.read_csv(DEMO_SAMPLE_PATH).sample(1)
    record = json.loads(row.to_json(orient="records"))[0]
    actual_fraud = int(record.pop("actual_fraud"))
    return {"transaction": record, "actual_fraud": actual_fraud}
