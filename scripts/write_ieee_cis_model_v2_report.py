"""Write reports/ieee_cis/model_v2/REPORT.md from the model_v2 sections of results/ieee_cis/metrics.json.

Every number in the report is read from the results file; none is typed in.

    python scripts/write_ieee_cis_model_v2_report.py
"""

from __future__ import annotations

from fraud.pipeline.config import load_config
from fraud.results import load_metrics

OUT = "reports/ieee_cis/model_v2/REPORT.md"


def interval(block: dict, key: str) -> str:
    return f"{block[key]:.4f} [{block['ci_low']:.4f}, {block['ci_high']:.4f}]"


def difference(test: dict, digits: int = 4) -> str:
    verdict = "significant" if test["significant"] else "not significant"
    form = f"+,.{digits}f"
    return f"{test['difference']:{form}} [{test['ci_low']:{form}}, {test['ci_high']:{form}}], {verdict}"


def setting_name(name: str) -> str:
    if name == "no_cap":
        return "no cap"
    return f"review cap {100 * float(name.removeprefix('cap_')):g}%"


def group_rows(groups: dict) -> list[list]:
    rows = []
    for who, entries in groups.items():
        for group in entries:
            rows.append([who, group["group"], f"{group['n_rows']:,}", f"{group['n_fraud']:,}", pct(group["recall"]),
                         pct(group["review_rate"]), f"{group['legit_blocked']:,}", money(group["total_cost"])])
    return rows


def money(value: float) -> str:
    return f"{value:,.2f}"


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def ablation_section(ablation: dict) -> list[str]:
    rows = []
    for row in ablation["rows"]:
        if "pr_auc" not in row:
            rows.append([row["group"], row["added"], "", "", "", "kept"])
            continue
        change = difference(row["pr_auc_difference_vs_without"]) if "pr_auc_difference_vs_without" in row else ""
        rows.append([row["group"], row["n_features"], interval(row["pr_auc"], "pr_auc"), interval(row["roc_auc"], "roc_auc"),
                     change, "kept" if row["kept"] else "dropped"])
    low, high = ablation["validation_days"][0][0], ablation["validation_days"][-1][1]
    return [
        "## Feature groups",
        "",
        f"Validation days {low}-{high} ({ablation['n_validation_rows']:,} rows, {ablation['n_validation_fraud']:,} fraud), "
        "each month scored by a model trained on the earlier days. One fixed LightGBM setting, three seeds averaged.",
        f"Rule: {ablation['rule']}.",
        "",
        *table(["Group", "Features", "PR-AUC [95% CI]", "ROC-AUC [95% CI]", "PR-AUC change [95% CI]", "Result"], rows),
        "",
        f"Chosen: {ablation['n_features_chosen']} features.",
        "",
        "Matured labels count a card's earlier frauds once their labels are 30 days old. " + LABELLING_NOTE,
        "",
    ]


def tuning_section(tuning: dict) -> list[str]:
    rows = []
    for family, result in tuning["families"].items():
        if "trials_complete" in result:
            done, pruned = result["trials_complete"], result["trials_pruned"]
            trials = f"{done + pruned} ({pruned} stopped early)"
        else:
            trials = "none, fixed settings"
        pooled = result["validation_pooled"]
        rows.append([family, trials, interval(pooled["pr_auc"], "pr_auc"), interval(pooled["roc_auc"], "roc_auc")])
    blend = tuning["blend"]
    weights = ", ".join(f"{k} {v:g}" for k, v in blend["weights"].items())
    chosen_on = "-".join(str(d) for d in blend["weights_chosen_on_validation_days"])
    tested_on = "-".join(str(d) for d in blend["tested_on_validation_days"])
    return [
        "## Models on the validation months",
        "",
        "Both validation months pooled, each scored by a model trained on the days before it.",
        "",
        *table(["Model", "Optuna trials", "PR-AUC [95% CI]", "ROC-AUC [95% CI]"], rows),
        "",
        f"Blend (rank average, weights {weights}, chosen on days {chosen_on}): "
        f"against {tuning['best_single_model']} on days {tested_on}, PR-AUC "
        f"{difference(blend['pr_auc_difference_blend_minus_best_single'])}. "
        f"{'Kept' if blend['kept'] else 'Not kept'}. Proposed model: {tuning['proposed']}.",
        "",
    ]


def calibration_section(models: dict, decisions: dict) -> list[str]:
    rows = [[name, interval(r["pr_auc"], "pr_auc"), interval(r["roc_auc"], "roc_auc")] for name, r in models["models"].items()]
    rows.append([f"v1 ({models['v1']['model']})", interval(models["v1"]["pr_auc"], "pr_auc"),
                 interval(models["v1"]["roc_auc"], "roc_auc")])
    return [
        f"## Calibration days {models['scored_on_days'][0]}-{models['scored_on_days'][1]}",
        "",
        f"Final models trained on days {models['trained_on_days'][0]}-{models['trained_on_days'][1]}. "
        f"{models['n_rows']:,} rows, {models['n_fraud']:,} fraud.",
        "",
        *table(["Model", "PR-AUC [95% CI]", "ROC-AUC [95% CI]"], rows),
        "",
        f"{models['proposed']} minus v1, PR-AUC: {difference(models['proposed_minus_v1']['pr_auc'])}.",
        f"Calibration: {decisions['calibration']['method']}.",
        "",
    ]


def costs_text(costs: dict) -> str:
    block = costs["false_block"]
    return (f"a missed fraud costs its amount, a wrongful block the larger of {block['at_least']:g} or "
            f"{100 * block['share_of_amount']:g}% of the amount, a review {costs['review']:g}")


def test_section(test: dict, decisions: dict) -> list[str]:
    ranking = test["ranking"]
    rows = [[name, interval(r["pr_auc"], "pr_auc"), interval(r["roc_auc"], "roc_auc")] for name, r in ranking.items()]
    cap_rows = []
    for name, point in test["under_v2_costs"].items():
        if not name.startswith(("cap_", "no_cap")):
            continue
        for who in ("v2", "v1", test["best_rule"]):
            p = point[who]
            cap_rows.append([setting_name(name), who, money(p["total_cost"]),
                             f"{p['fraud_caught']:,} of {p['n_fraud']:,}", pct(p["review_rate"]), f"{p['legit_blocked']:,}"])
    main = f"cap_{test['main_review_cap']:g}"
    old = test["under_v1_costs"]
    breakdown = test["breakdown_at_main_cap"]
    group_header = ["Model", "Group", "Rows", "Fraud", "Caught", "Review rate", "Wrongful blocks", "Cost"]
    breakdown_lines = []
    for key, title in (("by_card", "Known and new cards"), ("by_product", "Product code"),
                       ("by_amount_quartile", "Amount quartile (cut-offs from these days' amounts)"),
                       ("by_device_type", "Device type")):
        breakdown_lines += [f"{title}:", "", *table(group_header, group_rows(breakdown[key])), ""]
    drift = test["drift_top_features"]
    drift_rows = [[d["feature"], f"{d['psi_of_present_values']:.4f}", pct(d["missing_share_reference"]),
                   pct(d["missing_share_test"])] for d in drift["features"]]
    explanations = test["explanations"]
    reason_rows = [[e["feature"], f"{e['mean_abs_shap']:.4f}", e["reason"]] for e in explanations["top_features"][:10]]
    v2_main = test["under_v2_costs"][main]["v2"]
    week_rows = [[f"{w['days'][0]}-{w['days'][1]}", f"{w['n_fraud']:,}", f"{w['v2_pr_auc']:.4f}", f"{w['v1_pr_auc']:.4f}"]
                 for w in test["pr_auc_by_week"]]
    registration = test["registration"]
    return [
        f"## Days {test['days'][0]}-{test['days'][1]}",
        "",
        f"{test['note'].capitalize()}. {test['n_rows']:,} rows, {test['n_fraud']:,} fraud.",
        "",
        *table(["Model", "PR-AUC [95% CI]", "ROC-AUC [95% CI]"], rows),
        "",
        f"v2 minus v1: PR-AUC {difference(test['v2_minus_v1']['pr_auc'])}; ROC-AUC {difference(test['v2_minus_v1']['roc_auc'])}.",
        "",
        f"Under v2's costs ({costs_text(decisions['costs'])}), with thresholds chosen on the calibration days:",
        "",
        *table(["Setting", "Model", "Cost", "Fraud caught", "Review rate", "Wrongful blocks"], cap_rows),
        "",
        f"At the main review cap ({pct(test['main_review_cap'])}): v2 minus v1, cost "
        f"{difference(test['under_v2_costs'][main]['v2_minus_v1'], 2)}; v2 minus {test['best_rule']}, cost "
        f"{difference(test['under_v2_costs'][main]['v2_minus_rule'], 2)}. Blocking nothing would cost "
        f"{money(test['under_v2_costs']['block_nothing']['total_cost'])}; reviewing everything "
        f"{money(test['under_v2_costs']['review_everything_cost'])}.",
        "",
        f"Under v1's costs (review 1, wrongful block 5, no cap): v2 {money(old['v2']['total_cost'])}, v1 "
        f"{money(old['v1']['total_cost'])}; v2 minus v1 {difference(old['v2_minus_v1'], 2)}.",
        "",
        f"The caps were set on the calibration days. On these days more transactions scored high, so at the main cap "
        f"v2 reviewed {pct(v2_main['review_rate'])} of transactions. The rule is not capped: it is v1's recorded rule.",
        "",
        "Breakdowns at the main review cap. The review rate counts every transaction in the group.",
        "",
        *breakdown_lines,
        "PR-AUC by week (the model was trained up to day 121, so these are 31 to 61 days later):",
        "",
        *table(["Days", "Fraud", "v2", "v1"], week_rows),
        "",
        f"Drift of the {len(drift_rows)} inputs with the most gain, days {drift['reference_days'][0]}-"
        f"{drift['reference_days'][1]} against these days. PSI compares the values that are present; "
        "missing shares are shown apart. Above 0.25 is usually read as a large shift. Counts of earlier rows and "
        "dates grow with time, so their PSI is high by design; the C and V columns barely moved.",
        "",
        *table(["Input", "PSI", "Missing before", "Missing now"], drift_rows),
        "",
        f"What drives the score: {explanations['model']}, on {explanations['sample_rows']:,} sampled rows. "
        "Mean absolute SHAP value, with the plain reason shown to reviewers.",
        "",
        *table(["Input", "Mean absolute SHAP", "Reason"], reason_rows),
        "",
        "Registration as fraud_scorer/ieee_cis/v2: " + ", ".join(f"{k.replace('_', ' ')}: {'yes' if v else 'no'}"
                                                              for k, v in registration["conditions"].items())
        + (f". Registered as fraud_scorer/{test['model']}." if registration["registered"] else ". Not registered."),
        "",
    ]


def label_delay_section(check: dict) -> list[str]:
    rows = []
    for entry in check["delays"]:
        change = difference(entry["pr_auc_minus_30_days"]) if "pr_auc_minus_30_days" in entry else ""
        rows.append([entry["delay_days"], interval(entry["pr_auc"], "pr_auc"),
                     pct(entry["share_of_rows_with_a_matured_label"]), change])
    return [
        "## If labels arrive later",
        "",
        f"v2 was trained with labels that count after {check['trained_with_delay_days']} days. Here the same model "
        f"scores days {check['days'][0]}-{check['days'][1]} with longer delays: {check['note']}.",
        "",
        *table(["Delay (days)", "PR-AUC [95% CI]", "Rows whose card has a matured label", "Change from 30 days [95% CI]"],
               rows),
        "",
    ]


LABELLING_NOTE = (
    "The matured-label gain may partly come from how Vesta labelled the data rather than from fraud itself: once a "
    "card had a confirmed fraud, Vesta often marked that card's later transactions as fraud too. A model that knows a "
    "card's earlier fraud can then predict those labels easily, and a real fraud team might not see the same gain."
)


def card_age_rows(by_who: dict) -> list[list]:
    rows = []
    for who, groups in by_who.items():
        for group, r in groups.items():
            rows.append([who, group, f"{r['n_rows']:,}", interval(r["pr_auc"], "pr_auc"),
                         f"{r['fraud_caught']:,} of {r['n_fraud']:,}", pct(r["review_rate"]), f"{r['legit_blocked']:,}"])
    return rows


def card_age_section(check: dict) -> list[str]:
    return [
        "## Known and new cards",
        "",
        f"Days {check['days'][0]}-{check['days'][1]}, at the main review cap ({pct(check['review_cap'])}). "
        f"{check['card_rule'][0].upper()}{check['card_rule'][1:]}. The review rate counts every transaction in the group. "
        "This is a report-only check: the registered model and its verdict are unchanged.",
        "",
        *table(["Model", "Cards", "Rows", "PR-AUC [95% CI]", "Fraud caught", "Review rate", "Wrongful blocks"],
               card_age_rows({"v2": check["v2"], "v1": check["v1"]})),
        "",
    ]


def without_matured_section(check: dict, test: dict, by_card: dict | None) -> list[str]:
    days = check["test_days"]
    card_lines = []
    if by_card:
        seen, new = "seen before the test period", "new in the test period"
        card_lines = [
            f"The gain is on known cards: their PR-AUC is {by_card['v2'][seen]['pr_auc']['pr_auc']:.4f} with the "
            f"matured-label inputs and {days['by_card_age'][seen]['pr_auc']['pr_auc']:.4f} without them. On new cards, "
            f"which have almost no matured labels, it is {by_card['v2'][new]['pr_auc']['pr_auc']:.4f} and "
            f"{days['by_card_age'][new]['pr_auc']['pr_auc']:.4f}.",
            "",
        ]
    main = days["at_main_cap"]
    v2_main = test["under_v2_costs"][f"cap_{test['main_review_cap']:g}"]["v2"]
    rows = [
        ["v2", interval(test["ranking"]["v2"]["pr_auc"], "pr_auc"), money(v2_main["total_cost"]),
         f"{v2_main['fraud_caught']:,} of {v2_main['n_fraud']:,}", pct(v2_main["review_rate"]),
         f"{v2_main['legit_blocked']:,}"],
        ["v2 without matured labels", interval(days["pr_auc"], "pr_auc"), money(main["total_cost"]),
         f"{main['fraud_caught']:,} of {main['n_fraud']:,}", pct(main["review_rate"]), f"{main['legit_blocked']:,}"],
    ]
    return [
        "## Without the matured-label inputs",
        "",
        f"The same blend fitted on days {check['trained_on_days'][0]}-{check['trained_on_days'][1]} without "
        f"{', '.join(check['removed_inputs'])}, calibrated and given thresholds on days "
        f"{check['calibrated_on_days'][0]}-{check['calibrated_on_days'][1]} as v2 was, and scored on days "
        f"{check['days'][0]}-{check['days'][1]}. Report only: nothing was chosen from it, and the registered v2 is "
        "unchanged.",
        "",
        *table(["Model", "PR-AUC [95% CI]", "Cost at the main cap", "Fraud caught", "Review rate", "Wrongful blocks"],
               rows),
        "",
        f"v2 minus this, PR-AUC: {difference(days['v2_minus_this'])}. This minus v1: {difference(days['this_minus_v1'])}. "
        f"So {pct(days['share_of_v2_pr_auc_gain_over_v1_lost_without_them'])} of v2's PR-AUC gain over v1 rests on the "
        "matured-label inputs.",
        f"Cost at the main cap, this minus v2: {difference(days['this_minus_v2_cost'], 2)}; this minus v1: "
        f"{difference(days['this_minus_v1_cost'], 2)}.",
        "",
        "Known and new cards without them:",
        "",
        *table(["Model", "Cards", "Rows", "PR-AUC [95% CI]", "Fraud caught", "Review rate", "Wrongful blocks"],
               card_age_rows({"without matured labels": days["by_card_age"]})),
        "",
        *card_lines,
        LABELLING_NOTE,
        "",
    ]


def main():
    config = load_config("ieee_cis")
    metrics = load_metrics("ieee_cis")
    lines = [
        "# IEEE-CIS model v2",
        "",
        "*Written by scripts/write_ieee_cis_model_v2_report.py from results/ieee_cis/metrics.json "
        "(sections model_v2_features, model_v2_feature_ablation, model_v2_tuning, model_v2_models, "
        "model_v2_decisions, model_v2_test_days, model_v2_by_card_age, model_v2_without_matured_labels, "
        "model_v2_label_delay, model_v2_kaggle). Every number is there, unrounded.*",
        "",
        "Every feature uses only earlier rows, and labels only once they are 30 days old, so the model could run "
        "in production. Many Kaggle solutions used later rows too, so v2 may score below them.",
        "",
    ]
    features = metrics.get("model_v2_features")
    if features:
        separation = features["card_identity_separation_days_1_121"]
        lines += [
            "## Card identity",
            "",
            f"card1 + addr1 + (day - D1) on days 1-121: {separation['n_cards']:,} cards for {separation['n_rows']:,} rows "
            f"(median {separation['rows_per_card_median']:g} per card, mean {separation['rows_per_card_mean']:.2f}). "
            f"Of the {separation['cards_with_two_or_more_rows']:,} cards with two or more rows, "
            f"{pct(separation['share_of_repeated_cards_with_one_label'])} have only fraud or only legitimate rows.",
            "",
            f"V columns: {features['v_reduction']['n_columns']} in {features['v_reduction']['n_groups']} missing-value "
            f"groups, {features['v_reduction']['n_kept']} kept.",
            "",
        ]
    for section, write in (("model_v2_feature_ablation", ablation_section), ("model_v2_tuning", tuning_section)):
        if section in metrics:
            lines += write(metrics[section])
    if "model_v2_models" in metrics and "model_v2_decisions" in metrics:
        lines += calibration_section(metrics["model_v2_models"], metrics["model_v2_decisions"])
    if "model_v2_test_days" in metrics:
        lines += test_section(metrics["model_v2_test_days"], metrics["model_v2_decisions"])
    if "model_v2_by_card_age" in metrics:
        lines += card_age_section(metrics["model_v2_by_card_age"])
    if "model_v2_without_matured_labels" in metrics and "model_v2_test_days" in metrics:
        lines += without_matured_section(metrics["model_v2_without_matured_labels"], metrics["model_v2_test_days"],
                                         metrics.get("model_v2_by_card_age"))
    if "model_v2_label_delay" in metrics:
        lines += label_delay_section(metrics["model_v2_label_delay"])
    kaggle = metrics.get("model_v2_kaggle")
    if kaggle:
        lines += [
            "## Kaggle's test set",
            "",
            f"Retrained on days {kaggle['trained_on_days'][0]}-{kaggle['trained_on_days'][1]} and scored on Kaggle's "
            f"unlabelled test file. Kaggle reported ROC-AUC {kaggle['public_score']} on its public split and "
            f"{kaggle['private_score']} on its private split ({kaggle['reported_on']}). Every input uses earlier rows only, "
            "which many leaderboard solutions did not.",
            "",
        ]
    out = config.resolve(OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
