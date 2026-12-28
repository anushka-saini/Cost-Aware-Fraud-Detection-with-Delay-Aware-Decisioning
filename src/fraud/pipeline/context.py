"""What every stage gets: the dataset config, where to write, and how to record numbers.

Outputs of a dataset ``<ds>``:

* ``results/<ds>/metrics.json``  every number, with the stage that produced it
* ``reports/<ds>/NN_<stage>.md``  the stage's short write-up (and ``figures/``)
* ``models/runs/<ds>/``           fitted models and score arrays (not in git)

PaySim's models v1-v3 record (``results/metrics.json``) is read, never written.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fraud.config import get_settings
from fraud.pipeline.config import DatasetConfig, output_root
from fraud.results import _jsonable, load_metrics, record


@contextmanager
def dataset_settings(config: DatasetConfig):
    """Run with the dataset's costs and bootstrap settings.

    ``fraud.evaluation`` reads costs and the bootstrap size from the global
    settings; this swaps in the dataset's values and puts the old ones back.
    """
    settings = get_settings()
    keys = {"cost_false_block": config.cost_false_block, "cost_review": config.cost_review,
            "n_bootstrap": config.n_bootstrap, "seed": config.bootstrap_seed}
    saved = {k: getattr(settings, k) for k in keys}
    for k, v in keys.items():
        setattr(settings, k, v)
    try:
        yield settings
    finally:
        for k, v in saved.items():
            setattr(settings, k, v)


def _call_with_settings(config, fn, args, kwargs):
    with dataset_settings(config):
        return fn(*args, **kwargs)


def run_parallel(config, calls, n_jobs: int | None = None) -> list:
    """Run independent ``(fn, args, kwargs)`` calls in worker processes and return
    their results in order.

    Only for pure calls whose randomness comes from an explicit or settings
    seed (the bootstrap helpers), so the results are identical to running them
    one after another. Each worker applies the dataset's settings first.
    ``FRAUD_JOBS`` caps the number of processes (1 = no workers).
    """
    import os

    calls = list(calls)
    limit = int(os.environ.get("FRAUD_JOBS", 0)) or max(1, (os.cpu_count() or 2) - 1)
    n_jobs = min(n_jobs or limit, limit, len(calls))
    if n_jobs <= 1:
        return [_call_with_settings(config, fn, args, kwargs) for fn, args, kwargs in calls]
    from joblib import Parallel, delayed, parallel_config
    # Workers keep the main process's BLAS/OpenMP thread count: joblib would
    # otherwise give each fewer threads, which changes floating-point sums in
    # the calibrator fits in the last bits and breaks exact reproduction.
    with parallel_config(backend="loky", inner_max_num_threads=os.cpu_count()):
        return Parallel(n_jobs=n_jobs)(
            delayed(_call_with_settings)(config, fn, args, kwargs) for fn, args, kwargs in calls)


class StageContext:
    def __init__(self, config: DatasetConfig, stage_id: str, stage_name: str, log=None):
        self.config = config
        self.stage_id = stage_id
        self.stage_name = stage_name
        self.dataset = config.name
        root = output_root()
        self.results_dir = root / "results" / self.dataset
        self.reports_dir = root / "reports" / self.dataset
        self.runs_dir = root / "models" / "runs" / self.dataset
        for d in (self.results_dir, self.reports_dir / "figures", self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._log = log or (lambda m: print(m, flush=True))
        self.started = time.time()

    # --- logging -----------------------------------------------------------

    def log(self, message: str):
        self._log(f"[{self.dataset} {self.stage_id}] {message}")

    @property
    def source(self) -> str:
        return f"fraud run --dataset {self.dataset} --stage {self.stage_id} (src/fraud/stages/{self.module_name}.py)"

    @property
    def module_name(self) -> str:
        return f"s{self.stage_id}_{self.stage_name}"

    # --- numbers -----------------------------------------------------------

    def record(self, section: str, payload: dict) -> dict:
        """Write a section of results/<ds>/metrics.json."""
        return record(section, payload, self.source, dataset=self.dataset)

    def metrics(self) -> dict:
        return load_metrics(self.dataset)

    def section(self, name: str) -> dict:
        metrics = self.metrics()
        if name not in metrics:
            raise RuntimeError(f"{self.dataset}: section {name!r} is missing from results/{self.dataset}/metrics.json; "
                               "run the stage that writes it first")
        return metrics[name]

    def legacy_record(self) -> dict:
        """The frozen models v1-v3 record (PaySim only)."""
        path = self.config.resolve(self.config["frozen"]["record"])
        return json.loads(path.read_text(encoding="utf-8"))

    # --- files -------------------------------------------------------------

    def save_json(self, name: str, payload) -> Path:
        path = self.results_dir / name
        path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
        return path

    def save_arrays(self, name: str, **arrays) -> Path:
        path = self.runs_dir / name
        np.savez_compressed(path, **arrays)
        return path

    def load_arrays(self, name: str):
        path = self.runs_dir / name
        if not path.exists():
            raise RuntimeError(f"{path} is missing; run the stage that writes it first")
        return np.load(path, allow_pickle=False)

    def write_report(self, title: str, body: str) -> Path:
        path = self.reports_dir / f"{self.stage_id}_{self.stage_name}.md"
        header = (f"# {self.stage_id} {title}\n\n"
                  f"*Dataset: {self.config.title} (`{self.dataset}`). Written by `{self.source}`. "
                  f"Every number here is in `results/{self.dataset}/metrics.json`, unrounded.*\n\n")
        path.write_text(header + body.strip() + "\n", encoding="utf-8")
        return path

    def figure_path(self, name: str) -> Path:
        return self.reports_dir / "figures" / f"{self.stage_id}_{name}.png"
