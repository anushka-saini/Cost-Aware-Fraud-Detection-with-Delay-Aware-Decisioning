"""Stage 05's comparison: every model on the comparison (calibration) period.

The same steps model v3 used (``scripts/model_comparison.py compare``), with the
names and days taken from the config:

* each model's 5-seed average: PR-AUC and ROC-AUC with bootstrap intervals,
  the seeds' spread, and its operating point (calibrated and thresholded on
  the comparison period, so that cost is in sample);
* the check day: calibration and thresholds fitted on the earlier days of the
  period, cost measured on the check day (out of sample);
* paired bootstrap tests against the reference model and the baseline, with
  a Holm correction across all models in each comparison;
* an optional stacked ensemble, fitted on the earlier days and judged on the
  check day only;
* the proposal: another model replaces the reference only with a significant
  win over it after Holm.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from fraud.calibration import fit_calibrator
from fraud.evaluation import (
    cost_report,
    holm_adjust,
    paired_bootstrap_difference,
    paired_cost_difference,
    pr_auc,
    pr_auc_with_ci,
    roc_auc_with_ci,
    row_costs,
)
from fraud.pipeline.context import run_parallel
from fraud.protocol import calibrate_and_threshold, choose_thresholds, decision_settings

POINT_KEYS = ("t_review", "t_block", "total_cost", "fraud_allowed", "fraud_allowed_amount", "legit_reviewed",
              "legit_reviewed_pct", "legit_blocked", "block_precision", "block_recall", "block_f1",
              "n_fraud", "n_legit")
SUMMARY_POINT_KEYS = ("t_review", "t_block", "total_cost", "fraud_allowed", "legit_reviewed_pct", "legit_blocked",
                      "block_precision", "block_recall", "block_f1")


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class Comparison:
    def __init__(self, config, y, amounts, days):
        self.config = config
        self.y, self.amounts, self.days = np.asarray(y), np.asarray(amounts), np.asarray(days)
        self.check_days = config.check_days
        self.on_check = np.isin(self.days, self.check_days)
        self.alpha = config.significance
        self.methods = tuple(config["decisions"]["calibration_methods"])
        self.check_method = config["decisions"]["check_calibration"]
        self.thresholds = decision_settings(config)

    # --- one model -----------------------------------------------------------

    def summarise(self, raw_by_seed: dict):
        ensemble = np.mean(list(raw_by_seed.values()), axis=0)
        seed_pr_auc = [pr_auc(self.y, s) for s in raw_by_seed.values()]
        chosen = calibrate_and_threshold(ensemble, self.y, self.amounts, self.days, self.methods, self.check_days,
                                         **self.thresholds)
        point = chosen["thresholds_eval_2"]["robust"]
        return ensemble, {
            "pr_auc": pr_auc_with_ci(self.y, ensemble),
            "roc_auc": roc_auc_with_ci(self.y, ensemble),
            "seed_pr_auc": {"values": seed_pr_auc, "mean": float(np.mean(seed_pr_auc)),
                            "std": float(np.std(seed_pr_auc)), "min": float(np.min(seed_pr_auc)),
                            "max": float(np.max(seed_pr_auc))},
            "calibration": chosen["calibration"]["method"],
            "operating_point": {k: point[k] for k in SUMMARY_POINT_KEYS},
        }

    def check_day_test(self, raw):
        """Fit on the period's earlier days, measure on the check day."""
        fit, check = ~self.on_check, self.on_check
        y, amounts = self.y, self.amounts
        calibrator = fit_calibrator(raw[fit], y[fit], self.check_method)
        probs = calibrator.transform(raw)
        safe = choose_thresholds(y[fit], probs[fit], amounts[fit], **self.thresholds)["robust"]
        t_review, t_block = safe["t_review"], safe["t_block"]
        point = cost_report(y[check], probs[check], amounts[check], t_review, t_block)
        summary = {
            "pr_auc": pr_auc_with_ci(y[check], raw[check]),
            "operating_point": {k: point[k] for k in POINT_KEYS},
            "fit_days_cost_at_these_thresholds": safe["total_cost"],
        }
        return summary, row_costs(y[check], probs[check], amounts[check], t_review, t_block)

    def one_model(self, by_seed):
        ensemble, row = self.summarise(by_seed)
        row["check_day"], costs = self.check_day_test(ensemble)
        return ensemble, row, costs

    def better(self, new, old):
        test = paired_bootstrap_difference(self.y, new, old)
        return test, bool(test["significant"] and test["difference"] > 0)

    # --- everything ---------------------------------------------------------

    def leaderboard(self, raw: dict, labels: dict, log=print) -> dict:
        models = self.config["models"]
        reference, baseline = models["reference"], models.get("baseline")
        y = self.y
        rows, ensembles, check_costs = {}, {}, {}
        # Each model's summary and check-day test are independent: run them side by side.
        results = run_parallel(self.config, [(self.one_model, (by_seed,), {}) for by_seed in raw.values()])
        for name, (ensemble, row, costs) in zip(raw, results, strict=True):
            ensembles[name], rows[name], check_costs[name] = ensemble, row, costs
            log(f"{name:22s} PR-AUC {rows[name]['pr_auc']['pr_auc']:.4f}   check day PR-AUC "
                f"{rows[name]['check_day']['pr_auc']['pr_auc']:.4f}, check-day cost "
                f"{rows[name]['check_day']['operating_point']['total_cost']:,.0f}")

        stacking = models.get("stacking")
        stacker = None
        if stacking:
            members = [n for n in stacking["members"] if n in ensembles]
            nets = [n for n in stacking.get("plus_best_of", []) if n in ensembles]
            if nets:
                members.append(max(nets, key=lambda n: rows[n]["pr_auc"]["pr_auc"]))
            if len(members) >= 2:
                inputs = np.column_stack([logit(ensembles[n]) for n in members])
                fit = ~self.on_check
                stacker = LogisticRegression(max_iter=1000).fit(inputs[fit], y[fit])
                ensembles["stacked"] = stacker.predict_proba(inputs)[:, 1]
                check, check_costs["stacked"] = self.check_day_test(ensembles["stacked"])
                rows["stacked"] = {"check_day": check, "members": members,
                                   "stacker_coefficients": dict(zip(members, stacker.coef_[0].tolist(), strict=True)),
                                   "note": "fitted on the period's earlier days; judged on the check day only"}
                log(f"{'stacked':22s} check day PR-AUC {check['pr_auc']['pr_auc']:.4f}, check-day cost "
                    f"{check['operating_point']['total_cost']:,.0f}  (members {members})")

        # Does the tuned reference beat a simpler version of itself? (model v3: tuned LightGBM vs model v2's settings.)
        main = reference
        promote_check = None
        simpler = models.get("promote_reference_if_better_than")
        if simpler and simpler in ensembles and reference in ensembles:
            promote_check, keep = self.better(ensembles[reference], ensembles[simpler])
            main = reference if keep else simpler

        # The paired tests, all independent (each seeds its own resamples): collected, then run side by side.
        tests = []
        for name in rows:
            rows[name]["label"] = labels.get(name, name)
            if name == "stacked":
                on = self.on_check
                tests.append((name, "vs_reference", y[on], ensembles["stacked"][on], ensembles[main][on], "pr_auc"))
                if baseline:
                    tests.append((name, "vs_baseline", y[on], ensembles["stacked"][on], ensembles[baseline][on], "pr_auc"))
                rows[name]["tests_on"] = "check day"
                continue
            rows[name]["tests_on"] = "whole comparison period"
            tests.append((name, "vs_reference", y, ensembles[name], ensembles[main], "pr_auc"))
            if baseline:
                tests.append((name, "vs_baseline", y, ensembles[name], ensembles[baseline], "pr_auc"))
            tests.append((name, "roc_vs_reference", y, ensembles[name], ensembles[main], "roc_auc"))
        log(f"{len(tests)} paired bootstrap tests")
        results = run_parallel(self.config, [(paired_bootstrap_difference, (t[2], t[3], t[4]), {"metric": t[5]})
                                             for t in tests])
        for (name, key, *_), result in zip(tests, results, strict=True):
            rows[name][key] = result

        self._holm(rows, "vs_reference", [n for n in rows if n != main])
        if baseline:
            self._holm(rows, "vs_baseline", [n for n in rows if n != baseline])
        self._holm(rows, "roc_vs_reference", [n for n in rows if n not in (main, "stacked")])
        for name in rows:
            rows[name]["verdict_vs_reference"] = "reference" if name == main else self.verdict(rows[name]["vs_reference"])
            if baseline:
                rows[name]["verdict_vs_baseline"] = ("reference" if name == baseline
                                                     else self.verdict(rows[name]["vs_baseline"]))
        if baseline:
            for name in rows:
                if name != baseline:
                    rows[name]["check_day"]["cost_minus_baseline"] = paired_cost_difference(
                        check_costs[name], check_costs[baseline])

        not_eligible = set(models.get("not_eligible", []))
        challengers = [n for n in rows if n != main and n not in not_eligible
                       and rows[n]["verdict_vs_reference"] == "significantly better"]
        proposed = max(challengers, key=lambda n: rows[n]["vs_reference"]["difference"]) if challengers else main
        payload = {
            "reference_model": main, "reference_vs_simpler": promote_check, "proposed": proposed,
            "significance_rule": (f"paired bootstrap with {self.config.n_bootstrap} resamples; p-value from the "
                                  "bootstrap standard error; Holm correction across all models within each comparison; "
                                  f"significant when the Holm-adjusted p < {self.alpha}"),
            "leaderboard": rows,
        }
        if baseline:
            payload["proposed_vs_baseline"] = rows[proposed]["vs_baseline"]
        return payload, ensembles, stacker

    def _holm(self, rows, key, names):
        if not names:
            return
        adjusted = holm_adjust({n: rows[n][key]["p_normal"] for n in names})
        for name in names:
            rows[name][key]["p_holm"] = adjusted[name]
            rows[name][key]["significant_after_holm"] = bool(adjusted[name] < self.alpha)

    @staticmethod
    def verdict(test):
        if not test["significant_after_holm"]:
            return "comparable"
        return "significantly better" if test["difference"] > 0 else "significantly worse"
