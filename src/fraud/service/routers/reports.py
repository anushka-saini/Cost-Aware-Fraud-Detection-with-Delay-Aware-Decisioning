"""The analysis pipeline's stage reports (reports/<dataset>/), for the
dashboard's Reports page: /ops/reports.

The reports are the project's published results, so like /ops/results/metrics
these endpoints need no sign-in (an <img> tag cannot send a token anyway).
"""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from fraud.config import PROJECT_ROOT

router = APIRouter(prefix="/ops/reports", tags=["reports"])
REPORTS_DIR = PROJECT_ROOT / "reports"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")
FIRST = ("REPORT", "MODEL_CARD")          # shown before the numbered stage reports


def _title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def _report_order(path: Path) -> tuple:
    """REPORT and MODEL_CARD first, then the stage reports by name."""
    position = FIRST.index(path.stem) if path.stem in FIRST else len(FIRST)
    return position, path.stem


def _report_path(dataset_dir: Path, name: str) -> Path | None:
    """reports/<dataset>/<name>.md, or a folder's own report: reports/<dataset>/<name>/REPORT.md."""
    for path in (dataset_dir / f"{name}.md", dataset_dir / name / "REPORT.md"):
        if path.is_file():
            return path
    return None


def _reports(dataset_dir: Path) -> list[dict]:
    files = sorted(dataset_dir.glob("*.md"), key=_report_order)
    folders = sorted(p for p in dataset_dir.iterdir() if p.is_dir() and (p / "REPORT.md").is_file())
    listed = [{"name": p.stem, "title": _title(p)} for p in files]
    listed += [{"name": p.name, "title": _title(p / "REPORT.md")} for p in folders]
    return listed


def _dataset_dir(dataset: str) -> Path:
    path = REPORTS_DIR / dataset
    if not SAFE_NAME.match(dataset) or dataset == "archive" or not path.is_dir():
        raise HTTPException(404, f"No reports for dataset {dataset!r}")
    return path


@router.get("")
def list_reports():
    """Datasets with stage reports, and each report's title."""
    datasets = []
    for path in sorted(p for p in REPORTS_DIR.iterdir() if p.is_dir() and p.name != "archive"):
        reports = _reports(path)
        if reports:                       # a dataset whose pipeline has not run yet has none
            datasets.append({"dataset": path.name, "reports": reports})
    return {"datasets": datasets}


@router.get("/{dataset}/{name}")
def read_report(dataset: str, name: str):
    """One report's Markdown. Figures it links to are under /ops/reports/{dataset}/figures/."""
    folder = _dataset_dir(dataset)
    path = _report_path(folder, name) if SAFE_NAME.match(name) else None
    if path is None:
        raise HTTPException(404, f"No report {name!r} for {dataset}")
    return {"dataset": dataset, "name": name, "title": _title(path), "markdown": path.read_text(encoding="utf-8"),
            "updated_at": path.stat().st_mtime}


@router.get("/{dataset}/figures/{filename}")
def report_figure(dataset: str, filename: str):
    folder = _dataset_dir(dataset) / "figures"
    stem, _, suffix = filename.rpartition(".")
    suffix = suffix.lower()
    path = folder / filename
    if suffix not in ("png", "svg") or not SAFE_NAME.match(stem) or not path.is_file():
        raise HTTPException(404, "Figure not found")
    media_type = "image/svg+xml" if suffix == "svg" else "image/png"
    return FileResponse(path, media_type=media_type)
