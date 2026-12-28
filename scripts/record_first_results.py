"""Copy the figures model v1 reported into results/metrics.json.

Model v1's numbers were never produced by a script in this repository: they come
from the first README and notebooks 05 and 07. They are flawed (class
weights and thresholds were chosen on the held-out days), but they are part
of the project's history, and the dashboard shows model v1 -> model v2 -> model v3. Recording
them here means every number on the dashboard is read from metrics.json.

    python scripts/record_first_results.py
"""

from fraud.reporting import OLD, OLD_DEPLOYED, OLD_FLAWS
from fraud.results import record

SOURCE = "scripts/record_first_results.py (figures as first reported: model v1 README, notebooks 05 and 07)"


def main():
    models = {}
    for key, figures in OLD.items():
        models[key] = {**figures, "ci_low": figures["ci"][0], "ci_high": figures["ci"][1], "flaw": OLD_FLAWS[key]}
        del models[key]["ci"]
    record("first_results", {
        "split": "held_out (days 14-16)",
        "deployed": OLD_DEPLOYED,
        "warning": "class weights and thresholds were chosen by looking at the held-out days, so these "
                   "figures are optimistic and are not comparable with model v2 or model v3",
        "models": models,
    }, SOURCE)
    print("recorded first_results")


if __name__ == "__main__":
    main()
