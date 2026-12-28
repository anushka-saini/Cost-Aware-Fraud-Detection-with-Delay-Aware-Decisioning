"""The analysis pipeline's stage reports (reports/<dataset>/), for the dashboard's Reports page.

The reports are the project's published results, so like /results these
endpoints need no sign-in (an <img> tag cannot send a token anyway).
"""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from fraud.config import PROJECT_ROOT

router = APIRouter(prefix="/reports", tags=["reports"])
REPORTS_DIR = PROJECT_ROOT / "reports"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")
FIRST = ("REPORT", "MODEL_CARD")          # shown before the numbered stage reports


def _title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def _reports(dataset_dir: Path) -> list[dict]:
    files = sorted(dataset_dir.glob("*.md"), key=lambda p: (FIRST.index(p.stem) if p.stem in FIRST else len(FIRST), p.stem))
    return [{"name": p.stem, "title": _title(p)} for p in files]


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
    """One report's Markdown. Figures it links to are under /reports/{dataset}/figures/."""
    folder = _dataset_dir(dataset)
    path = folder / f"{name}.md"
    if not SAFE_NAME.match(name) or not path.is_file():
        raise HTTPException(404, f"No report {name!r} for {dataset}")
    return {"dataset": dataset, "name": name, "title": _title(path), "markdown": path.read_text(encoding="utf-8"),
            "updated_at": path.stat().st_mtime}


@router.get("/{dataset}/figures/{filename}")
def report_figure(dataset: str, filename: str):
    folder = _dataset_dir(dataset) / "figures"
    stem, _, suffix = filename.rpartition(".")
    path = folder / filename
    if suffix.lower() not in ("png", "svg") or not SAFE_NAME.match(stem) or not path.is_file():
        raise HTTPException(404, "Figure not found")
    return FileResponse(path, media_type="image/svg+xml" if suffix.lower() == "svg" else "image/png")
