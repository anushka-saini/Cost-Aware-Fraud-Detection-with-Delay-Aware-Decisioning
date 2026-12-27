"""Small helpers for the Markdown stage reports.

Numbers in a report are formatted for reading. The unrounded values are in
``results/<dataset>/metrics.json``; every report says so in its header.
"""

from __future__ import annotations

import math
from pathlib import Path


def fmt(value, kind: str = "auto") -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if kind == "pct":
        return f"{value:.2%}"
    if kind == "money":
        return f"{value:,.2f}"
    if kind == "int" or (isinstance(value, int) and kind == "auto"):
        return f"{int(value):,}"
    if kind == "p":
        return f"{value:.2e}" if value < 1e-3 else f"{value:.4f}"
    if kind == "threshold":
        return f"{value:.6g}"
    if abs(value) >= 1000:
        return f"{value:,.2f}"
    return f"{value:.4f}"


def table(headers: list[str], rows: list[list], kinds: list[str] | None = None) -> str:
    kinds = kinds or ["auto"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(fmt(v, k) for v, k in zip(row, kinds, strict=True)) + " |")
    return "\n".join(lines)


def ci(d: dict, key: str) -> str:
    return f"{d[key]:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]"


def diff_ci(test: dict, kind: str = "auto") -> str:
    return f"{fmt(test['difference'], kind)} [{fmt(test['ci_low'], kind)}, {fmt(test['ci_high'], kind)}]"


def days_text(days) -> str:
    days = list(days)
    if len(days) > 1 and days == list(range(days[0], days[-1] + 1)):
        return f"days {days[0]}–{days[-1]}"
    return "day " + str(days[0]) if len(days) == 1 else "days " + ", ".join(map(str, days))


def figure(path: Path, plot, size=(7, 3.2)) -> str | None:
    """Draw with ``plot(ax)`` and save; returns the Markdown image link, or None without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=size)
    plot(ax)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return f"![{path.stem}](figures/{path.name})"
