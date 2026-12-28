"""Compare a recomputed result with the frozen model v3 record, number by number.

``compare`` walks every leaf of the recorded section. Numbers must agree to
within ``tolerance`` (absolute), counts and yes/no values exactly, and
decision strings (verdicts, chosen methods, rule tiers) exactly. Keys that
start with ``_`` (source, timestamp, git hash) and free-text keys are skipped.
A recorded leaf with no recomputed counterpart is a failure, not a skip.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

TOLERANCE = 1e-6

# Prose written by the model v3 scripts: explanations, not results.
PROSE_KEYS = {
    "note", "notes", "question", "definition", "data", "evaluated_on", "lightgbm_settings",
    "significance_rule", "stacking_note", "cost_note", "threshold_rule", "decision_rule", "verdict",
    "what_this_is", "check", "quartiles_of", "measures", "how_rules_were_made", "tier_rule", "caveat",
    "candidate_rule", "best_rule_chosen_by", "label", "description", "isotonic_rejected_because", "source",
    "tests_on", "units", "reference", "created_at", "split", "training_rows", "search",
}


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare(recorded, recomputed, *, tolerance: float = TOLERANCE, aliases: Mapping[str, str] | None = None,
            skip_keys: set[str] | None = None, prose_keys: set[str] | None = None) -> dict:
    """Return counts and the first mismatches. ``aliases`` maps a recorded key
    name to the name the pipeline uses for it (applied at every level)."""
    aliases = dict(aliases or {})
    skip = set(skip_keys or ())
    prose = PROSE_KEYS if prose_keys is None else prose_keys
    out = {"numbers": 0, "exact": 0, "strings": 0, "mismatches": [], "missing": [], "max_abs_difference": 0.0}

    def walk(a, b, path):
        if isinstance(a, Mapping):
            if not isinstance(b, Mapping):
                out["missing"].append(f"{path} (recomputed is not a mapping)")
                return
            for key, value in a.items():
                if key.startswith("_") or key in skip:
                    continue
                if key in prose and isinstance(value, (str, dict, list)) and not _contains_number(value):
                    continue
                target = aliases.get(key, key)
                if target not in b:
                    out["missing"].append(f"{path}.{key}")
                    continue
                walk(value, b[target], f"{path}.{key}")
            return
        if isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                out["mismatches"].append({"path": path, "recorded": f"list of {len(a)}",
                                          "recomputed": f"{type(b).__name__} of {len(b) if hasattr(b, '__len__') else '?'}"})
                return
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{path}[{i}]")
            return
        if _is_number(a):
            if not _is_number(b):
                out["mismatches"].append({"path": path, "recorded": a, "recomputed": b})
                return
            out["numbers"] += 1
            if isinstance(a, float) and math.isnan(a):
                ok = isinstance(b, float) and math.isnan(b)
                difference = 0.0 if ok else math.inf
            else:
                difference = abs(float(a) - float(b))
                ok = difference <= tolerance
            if difference == 0:
                out["exact"] += 1
            if math.isfinite(difference):
                out["max_abs_difference"] = max(out["max_abs_difference"], difference)
            if not ok:
                out["mismatches"].append({"path": path, "recorded": a, "recomputed": b, "difference": difference})
            return
        out["strings"] += 1
        if a != b:
            out["mismatches"].append({"path": path, "recorded": a, "recomputed": b})

    walk(recorded, recomputed, "")
    out["passed"] = not out["mismatches"] and not out["missing"]
    out["n_mismatches"], out["n_missing"] = len(out["mismatches"]), len(out["missing"])
    out["mismatches"], out["missing"] = out["mismatches"][:25], out["missing"][:25]
    out["tolerance"] = tolerance
    return out


def _contains_number(value) -> bool:
    if _is_number(value):
        return True
    if isinstance(value, Mapping):
        return any(_contains_number(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_number(v) for v in value)
    return False


def summary_line(name: str, result: dict) -> str:
    status = "PASS" if result["passed"] else "FAIL"
    return (f"{status} {name}: {result['numbers']} numbers ({result['exact']} bit-identical, largest difference "
            f"{result['max_abs_difference']:.3g}), {result['strings']} decision values; "
            f"{result['n_mismatches']} mismatches, {result['n_missing']} missing")
