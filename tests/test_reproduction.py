"""Model v3 is frozen on PaySim.

* ``test_final_model_record_unchanged`` (always runs): the recorded model v3 numbers in
  results/metrics.json and the registered model v3 bundle are the ones published.
  Nothing may retrain, retune or retest model v3 and write over them.
* ``test_pipeline_reproduces_the_record`` (``pytest -m reproduction``, about 45
  minutes, needs the data and models/runs/model_comparison): runs all ten stages in frozen
  mode and requires every recorded model v3 number to come out within 1e-6.
"""

from __future__ import annotations

import json

import pytest

from fraud.config import PROJECT_ROOT

RECORD = PROJECT_ROOT / "results" / "metrics.json"

# The published model v3 numbers, copied from results/metrics.json when it was
# frozen (tag v3.0). They are checked exactly.
PUBLISHED = {
    ("final_test", "v3", "pr_auc", "pr_auc"): 0.8730114132414951,
    ("final_test", "v3", "pr_auc", "ci_low"): 0.8473532825701808,
    ("final_test", "v3", "pr_auc", "ci_high"): 0.8927410893581731,
    ("final_test", "v3", "operating_point", "total_cost"): 32586.0,
    ("final_test", "v3", "operating_point", "fraud_allowed"): 0,
    ("final_test", "v3", "operating_point", "legit_blocked"): 3,
    ("final_test", "v3_minus_v2", "cost", "difference"): -1158.0,
    ("final_test", "v3_minus_v2", "cost", "ci_low"): -1286.1,
    ("final_test", "v3_minus_v2", "cost", "ci_high"): -1026.925,
    ("calibration_and_thresholds", "safe_point", "t_review"): 0.00031622776601683794,
    ("calibration_and_thresholds", "safe_point", "t_block"): 0.71,
}


def get(record, path):
    for key in path:
        record = record[key]
    return record


def test_final_model_record_unchanged():
    if not RECORD.exists():
        pytest.skip("results/metrics.json is not present")
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    for path, value in PUBLISHED.items():
        assert get(record, path) == value, path
    assert record["final_test"]["deploy_v3"] is True
    assert record["calibration_and_thresholds"]["calibration"]["method"] == "platt"


def test_registered_final_bundle_unchanged():
    from fraud.registry import list_versions, load_bundle
    if "v3" not in list_versions("fraud_scorer"):
        pytest.skip("fraud_scorer v3 is not registered here")
    bundle = load_bundle("fraud_scorer", "v3")
    assert bundle["thresholds"] == {"t_review": 0.00031622776601683794, "t_block": 0.71}
    assert bundle["metrics"]["held_out"]["pr_auc"] == 0.8730114132414951
    assert bundle["metrics"]["held_out"]["total_cost"] == 32586.0


@pytest.mark.reproduction
def test_pipeline_reproduces_the_record():
    from fraud.cli import reproduce
    from fraud.pipeline.config import load_config
    config = load_config("paysim")
    needed = [config.resolve(config["data"]["raw"]), config.resolve(config["data"]["features"]),
              config.resolve(config["frozen"]["runs"]) / "lightgbm.joblib"]
    absent = [str(p) for p in needed if not p.exists()]
    if absent:
        pytest.skip(f"needs the PaySim data and the saved model v3 runs: {absent}")
    payload = reproduce(config)
    failed = [line for line in payload["lines"] if line.startswith("FAIL")]
    assert payload["passed"], "\n".join(failed)
