"""The ten analysis stages, in the order the project was analysed.

Each stage module has ``TITLE``, ``QUESTION``, ``SECTIONS`` (the config
sections it reads), ``UPSTREAM`` (metrics sections earlier stages wrote for
it), ``files(ctx)`` (data files it reads) and ``run(ctx)``. Run them with
``fraud run --dataset <ds> --stage NN`` or ``--all``.
"""

from importlib import import_module

STAGES = [
    ("01", "audit"),
    ("02", "splits"),
    ("03", "features"),
    ("04", "baselines"),
    ("05", "models"),
    ("06", "decisions"),
    ("07", "final_test"),
    ("08", "robustness"),
    ("09", "explain"),
    ("10", "package"),
]
IDS = [s for s, _ in STAGES]


def module(stage_id: str):
    name = dict(STAGES)[stage_id]
    return import_module(f"fraud.stages.s{stage_id}_{name}")
