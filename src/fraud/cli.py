"""The ``fraud`` command.

    fraud list                                   datasets and their stages
    fraud run --dataset paysim --stage 05        one stage (skipped if its inputs are unchanged)
    fraud run --dataset paysim --all             every stage in order
    fraud run --dataset paysim --from 05         stage 05 onwards
    fraud run ... --force                        rerun even if nothing changed
    fraud report --dataset paysim                assemble reports/<ds>/REPORT.md
    fraud reproduce --dataset paysim             the model v3 reproduction gate (frozen datasets)

Every stage writes its numbers to ``results/<ds>/metrics.json`` and its
write-up to ``reports/<ds>/NN_<stage>.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from fraud.adapters import DataMissing
from fraud.pipeline.config import available, load_config, output_root
from fraud.pipeline.context import StageContext, dataset_settings
from fraud.pipeline.state import StageState, fingerprint
from fraud.stages import IDS, STAGES, module


def upstream_part(ctx, mod) -> dict:
    metrics = ctx.metrics()
    out = {}
    for name in getattr(mod, "UPSTREAM", []):
        section = metrics.get(name)
        if section is not None:
            out[name] = {k: v for k, v in section.items() if k not in ("_generated_at", "_git_hash")}
    return out


def run_stage(config, stage_id: str, force: bool = False, **kwargs) -> dict:
    mod = module(stage_id)
    ctx = StageContext(config, stage_id, dict(STAGES)[stage_id])
    state = StageState(ctx.runs_dir)
    value = fingerprint(mod, config, list(mod.SECTIONS), [p for p in mod.files(ctx)], upstream_part(ctx, mod))
    report = ctx.reports_dir / f"{stage_id}_{dict(STAGES)[stage_id]}.md"
    if not force and state.is_current(stage_id, value) and report.exists():
        ctx.log("inputs unchanged since the last run: skipped (use --force to rerun)")
        return {"skipped": True}
    ctx.log(f"{mod.TITLE}: {mod.QUESTION}")
    start = time.time()
    with dataset_settings(config):
        result = mod.run(ctx, **kwargs) if kwargs else mod.run(ctx)
    # Recompute: the stage may have written sections later stages read.
    state.mark(stage_id, fingerprint(mod, config, list(mod.SECTIONS), [p for p in mod.files(ctx)], upstream_part(ctx, mod)),
               time.time() - start)
    ctx.log(f"done in {time.time() - start:.0f} s")
    return result or {}


def assemble_report(config) -> str:
    reports = output_root() / "reports" / config.name
    parts = [f"# {config.title}: the analysis\n",
             f"Assembled from the ten stage reports in `reports/{config.name}/` by `fraud report --dataset {config.name}`. "
             f"Every number is in `results/{config.name}/metrics.json` with the stage that produced it.\n"]
    if config.frozen:
        parts.append(f"> **Frozen dataset.** {config['frozen']['reason']} Stages 05-07 rebuild model v3's numbers from its saved "
                     "models to check the pipeline reproduces them; see [REPRODUCTION.md](REPRODUCTION.md).\n")
    parts.append("## Contents\n")
    for stage_id, _ in STAGES:
        mod = module(stage_id)
        parts.append(f"{int(stage_id)}. [{mod.TITLE}](#{stage_id}-{mod.TITLE.lower().replace(' ', '-')}): {mod.QUESTION}")
    parts.append("")
    for stage_id, name in STAGES:
        path = reports / f"{stage_id}_{name}.md"
        if path.exists():
            text = path.read_text(encoding="utf-8")
            parts.append(text.replace("# ", "## ", 1).replace("\n## ", "\n### "))
        else:
            parts.append(f"## {stage_id} {module(stage_id).TITLE}\n\n*Not run yet.*")
    out = "\n\n".join(parts) + "\n"
    (reports / "REPORT.md").write_text(out, encoding="utf-8")
    return str(reports / "REPORT.md")


def stale_stages(config) -> list[str]:
    """Stages whose code, config sections, files or upstream results changed since they last ran."""
    out = []
    for stage_id, name in STAGES:
        mod = module(stage_id)
        ctx = StageContext(config, stage_id, name, log=lambda m: None)
        value = fingerprint(mod, config, list(mod.SECTIONS), list(mod.files(ctx)), upstream_part(ctx, mod))
        if not StageState(ctx.runs_dir).is_current(stage_id, value):
            out.append(stage_id)
    return out


def reproduce(config, rerun: bool = True) -> dict:
    """Run every stage in frozen mode (or, with ``rerun=False``, require that each
    has already run on the current code and config), then gather every stage's
    comparison with the model v3 record."""
    from fraud.pipeline.reproduce import summary_line
    from fraud.results import load_metrics, record

    if not config.frozen:
        raise SystemExit(f"{config.name} is not a frozen dataset: there is no earlier record to reproduce")
    if rerun:
        for stage_id in IDS:
            run_stage(config, stage_id, force=True)
    else:
        stale = stale_stages(config)
        if stale:
            raise SystemExit(f"stages {stale} have not run on the current code and config: "
                             f"run `fraud run --dataset {config.name} --from {stale[0]}` first, or drop --collect")
    metrics = load_metrics(config.name)
    lines, sections, passed = [], {}, True
    for stage_id in IDS:
        block = metrics.get(f"reproduction_{stage_id}")
        if not block:
            continue
        for name, result in block.items():
            if name.startswith("_"):
                continue
            ok = bool(result.get("passed"))
            passed &= ok
            sections[name] = {"stage": stage_id, **result}
            lines.append(summary_line(name, result) if "numbers" in result else
                         f"{'PASS' if ok else 'FAIL'} {name}: " + ", ".join(f"{k} = {v}" for k, v in result.items() if k != "passed"))
    expected = {"01", "02", "03", "05", "06", "07", "08", "09", "10"}     # 04's rules are checked in 07
    absent = sorted(expected - {s for s in IDS if metrics.get(f"reproduction_{s}")})
    if absent:
        passed = False
        lines.append(f"FAIL stages {absent} recorded no comparison with model v3")
    payload = {"passed": passed, "tolerance": 1e-6, "rerun": rerun, "sections": sections, "lines": lines}
    record("reproduction", payload, f"fraud reproduce --dataset {config.name} (src/fraud/cli.py)", dataset=config.name)
    write_reproduction_report(config, payload)
    return payload


def write_reproduction_report(config, payload):
    sections = payload["sections"]
    rows = []
    for name, r in sections.items():
        if "numbers" in r:
            rows.append(f"| {name} | {r['stage']} | {r['numbers']:,} | {r['exact']:,} | {r['max_abs_difference']:.3g} | "
                        f"{r['strings']:,} | {r['n_mismatches']} | {r['n_missing']} | {'PASS' if r['passed'] else 'FAIL'} |")
    other = [line for line in payload["lines"] if not any(line.split(" ", 2)[1].rstrip(":") == n for n in sections
                                                          if "numbers" in sections[n])]
    compared = [r for r in sections.values() if "numbers" in r]
    totals = (f"| **all** | | **{sum(r['numbers'] for r in compared):,}** | **{sum(r['exact'] for r in compared):,}** | "
              f"**{max((r['max_abs_difference'] for r in compared), default=0):.3g}** | "
              f"**{sum(r['strings'] for r in compared):,}** | **{sum(r['n_mismatches'] for r in compared)}** | "
              f"**{sum(r['n_missing'] for r in compared)}** | **{'PASS' if all(r['passed'] for r in compared) else 'FAIL'}** |")
    table = "\n".join(["| recorded section | stage | numbers compared | bit-identical | largest difference | "
                       "decision values | mismatches | missing | result |",
                       "|---|---|---|---|---|---|---|---|---|", *rows, totals])
    how = ("" if payload.get("rerun", True) else
           " Collected with `--collect`: each stage's comparison is the one it recorded when it last ran, and every "
           "stage was checked to have run on the current code and config.")
    text = [
        f"# Reproduction of model v3 on {config.title}",
        f"Written by `fraud reproduce --dataset {config.name}`. Overall: **{'PASS' if payload['passed'] else 'FAIL'}**.",
        "Every stage ran in frozen mode: model v3's saved models were loaded (nothing retuned; the only refits are the "
        "deterministic LightGBM checks) and every recorded model v3 number was recomputed by the new stage code and compared "
        "with `results/metrics.json`. Numbers must agree to within 1e-6, counts and decisions exactly." + how,
        table,
        "## Other checks", "\n".join(f"- {line}" for line in other),
    ]
    failures = {n: r for n, r in sections.items() if not r.get("passed")}
    if failures:
        text.append("## Mismatches")
        for name, r in failures.items():
            text.append(f"### {name}\n\n```\n{json.dumps({k: r.get(k) for k in ('mismatches', 'missing')}, indent=1, default=str)[:4000]}\n```")
    path = output_root() / "reports" / config.name / "REPRODUCTION.md"
    path.write_text("\n\n".join(text) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fraud", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="datasets and stages")
    r = sub.add_parser("run", help="run stages")
    r.add_argument("--dataset", required=True)
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument("--stage", choices=IDS + [str(int(i)) for i in IDS])
    which.add_argument("--all", action="store_true")
    which.add_argument("--from", dest="start", choices=IDS)
    r.add_argument("--force", action="store_true")
    r.add_argument("--refreeze", action="store_true", help="stage 02: re-freeze a changed protocol (only before any model)")
    rep = sub.add_parser("report", help="assemble REPORT.md")
    rep.add_argument("--dataset", required=True)
    rp = sub.add_parser("reproduce", help="the model v3 reproduction gate")
    rp.add_argument("--dataset", default="paysim")
    rp.add_argument("--collect", action="store_true",
                    help="do not rerun: collect the comparisons of stages that already ran on the current code")
    args = parser.parse_args(argv)

    if args.command == "list":
        for name in available():
            config = load_config(name)
            print(f"{name:10s} {config.mode:9s} {config.title}")
        print("\nstages: " + ", ".join(f"{s} {n}" for s, n in STAGES))
        return 0
    config = load_config(args.dataset)
    try:
        if args.command == "report":
            print(assemble_report(config))
        elif args.command == "reproduce":
            payload = reproduce(config, rerun=not args.collect)
            assemble_report(config)
            print("\n".join(payload["lines"]))
            print(f"\nModel v3 reproduction: {'PASS' if payload['passed'] else 'FAIL'} (reports/{config.name}/REPRODUCTION.md)")
            return 0 if payload["passed"] else 1
        else:
            stages = IDS if args.all else IDS[IDS.index(args.start):] if args.start else [args.stage.zfill(2)]
            for stage_id in stages:
                kwargs = {"refreeze": True} if stage_id == "02" and args.refreeze else {}
                run_stage(config, stage_id, force=args.force or bool(kwargs), **kwargs)
            assemble_report(config)
    except DataMissing as error:
        print(f"\n{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
