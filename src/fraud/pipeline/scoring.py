"""The approved model as a ``fraud.serving.Scorer``, for stages 08-10.

Frozen mode: the registered bundle (PaySim: fraud_scorer v3, what the API
serves). Research mode: the proposed model's seeds with stage 06's calibrator
and thresholds, assembled in memory (stage 10 registers it).
"""

from __future__ import annotations

import joblib

from fraud.serving import Scorer


def approved_bundle(ctx) -> dict:
    config = ctx.config
    package = config["package"]
    if config.frozen:
        from fraud.registry import load_bundle
        return load_bundle(package["registry_name"], package["version"])
    decision = joblib.load(ctx.runs_dir / "decision.joblib")
    run = joblib.load(ctx.runs_dir / f"{decision['model']}.joblib")
    return {"model": [run["models"][s] for s in sorted(run["models"])], "calibrator": decision["calibrator"],
            "thresholds": decision["thresholds"], "feature_columns": run["features"],
            "name": package["registry_name"], "version": "candidate", "dataset": config.name,
            "family": decision["model"], "params": run["params"]}


def approved_scorer(ctx) -> Scorer:
    return Scorer(approved_bundle(ctx))
