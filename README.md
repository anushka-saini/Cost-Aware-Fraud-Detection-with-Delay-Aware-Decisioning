# Cost-Aware Fraud Detection

A fraud detection system for payments, built on PaySim (6.36 million simulated mobile-money transactions) and tested on IEEE-CIS (real card payments).

[![CI](https://github.com/anushka-saini/Cost-Aware-Fraud-Detection-with-Delay-Aware-Decisioning/actions/workflows/ci.yml/badge.svg)](https://github.com/anushka-saini/Cost-Aware-Fraud-Detection-with-Delay-Aware-Decisioning/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)](pyproject.toml)
[![Live demo: online](https://img.shields.io/badge/live_demo-online-2ea44f)](https://fraud-dashboard-ten-gray.vercel.app)

<p align="center"><img src="docs/media/step-up-to-review-queue.gif" width="880" alt="A payment in the demo payments app gets STEP_UP, the customer cancels the check, and the case appears in the dashboard's review queue"></p>

A payment comes in, the system decides in a few tens of milliseconds whether to approve it, ask the customer to verify, or block it, and anything doubtful lands in a review queue for an analyst.

The model is only part of it. Most of the work went into making the numbers honest, turning a score into a decision that weighs what each mistake costs, and running the whole thing the way a payments company would: an API for payment apps, a streaming pipeline for all traffic, and a dashboard for the fraud team.

The full write-up, with the method, results and limitations, is in the [project report (PDF)](docs/Fraud_Detection_Report.pdf).

## Live demo

| | Link |
|---|---|
| Payments app | https://fraud-payments-demo.vercel.app |
| Dashboard | https://fraud-dashboard-ten-gray.vercel.app |
| API docs | https://fraud-api-qaik.onrender.com/docs |

Sign in to the dashboard as `analyst` / `analyst123`.

The API runs on a free server that sleeps when nobody uses it, so the first page can take about two minutes to load.

## Results

Each model was scored once on test days it never trained on, at thresholds chosen on earlier days. Intervals are 95% bootstrap intervals. The review rate is the share of all transactions sent to review.

| Model | Test days | PR-AUC | Fraud caught | Review rate | Wrongful blocks | Total cost | Best rules' cost |
|---|---|---|---|---|---|---|---|
| PaySim v3 | 14–16: 1,202,642 transactions, 822 fraud | 0.8730 [0.8474, 0.8927] | 822 of 822 | 2.71% | 3 | 32,586.00 | 196,675.00 |
| IEEE-CIS v1 | 152–182: 89,326 transactions, 3,114 fraud | 0.3702 [0.3547, 0.3869] | 2,977 of 3,114 | 70.14% | 28 | 74,540.54 | 88,832.49 |
| IEEE-CIS v2 | 152–182: 89,326 transactions, 3,114 fraud | 0.6542 [0.6396, 0.6706] | 2,559 of 3,114 | 11.65% | 49 | 114,629.21 | 240,718.49 |

A missed fraud always costs its amount. For PaySim v3 and IEEE-CIS v1 a wrongful block costs 5 and a review 1. For IEEE-CIS v2 a wrongful block costs the larger of 25 or 10% of the amount, a review costs 3, and the thresholds send at most 10% of transactions to review on the days they were chosen on. So compare costs within a row, not across rows: under v2's costs, v1 would cost 234,674.56.

PaySim scores higher because its simulator leaves a trace in the account balances (see [limitations](#limitations)). IEEE-CIS is real card data from Vesta, with no balances. On Kaggle's own unlabelled IEEE-CIS test set, v2 scored ROC-AUC 0.955718 (public) and 0.924532 (private). The IEEE-CIS write-ups are [v1](reports/ieee_cis/REPORT.md), [v2](reports/ieee_cis/model_v2/REPORT.md) and the [comparison with PaySim](reports/cross_dataset.md).

Read the [limitations](#limitations) before quoting any of this. The short version: PaySim is simulated, and the model leans on a quirk of the simulator.

## How a payment is decided

Every transaction gets a fraud probability. Two thresholds turn it into an action:

| Probability | Decision | What the customer sees |
|---|---|---|
| below 0.000316 | APPROVE | The payment goes through |
| 0.000316 to 0.71 | STEP_UP | A one-time code before the payment goes through; failing it opens a case |
| 0.71 and above | BLOCK | The payment is stopped |

The thresholds were chosen by cost, not accuracy. A missed fraud costs its amount, wrongly blocking a good payment costs 5, and a review costs 1. These values are illustrative, and the dashboard's threshold simulator lets you change them and watch the result. The review threshold looks tiny because fraud is rare (0.07% of payments here) and missing one costs far more than checking one.

A few business rules (a blocked-recipient list, a single-payment limit) run next to the model. A rule can make a decision stricter but never looser. Changing the rules needs a second admin to approve, and every change can be previewed and rolled back.

<p align="center"><img src="docs/screenshots/20-demo-app-step-up.png" width="280" alt="Step-up in the demo payments app"></p>

## How the model got here

The first version of this project looked great and was wrong.

**Model v1** (Random Forest) reported strong numbers, but its class weights and thresholds had been tuned while looking at the test days. It also used hourly totals that leaked information from the future. Its numbers are kept in `results/` for the record, not for comparison.

**Model v2** (LightGBM, 5 seeds) redid everything with strict time splits: train on days 5 to 7, choose settings on days 8 to 10, calibrate and set thresholds on days 11 to 13, and score the held-out days once. It used 16 features built only from the past.

**Model v3** (tuned LightGBM, 5 seeds) came out of a fair comparison of nine model types, from logistic regression to CatBoost, XGBoost and four neural networks, plus a stacked ensemble and an autoencoder, all tuned on the same folds and compared on days 11 to 13. CatBoost, XGBoost and LightGBM were statistically tied, so we kept the simpler LightGBM family. Model v3 replaced v2 only because it passed a rule written into the script before the held-out days were scored: significantly better PR-AUC (+0.0098) and not more expensive (cost down by 1,158). The script refuses to run that test a second time.

| Model | PR-AUC on held-out days | Total cost | Wrongful blocks |
|---|---|---|---|
| v1 (not honest) | 0.8335 | 47,547 | 23 |
| v2 | 0.8632 | 33,744 | 3 |
| v3 (deployed) | 0.8730 | 32,586 | 3 |

The full leaderboard, calibration choice and threshold safety margins are in the [report](reports/paysim/REPORT.md) and on the dashboard's Model lab page.

<a href="docs/screenshots/08-model-lab.png"><img src="docs/media/model-lab.png" width="880" alt="Model lab"></a>

## The system

```mermaid
flowchart LR
    app[Payments app] -- "POST /v1/decisions" --> api[Decisions API]
    gen[Company traffic] --> rp[(Redpanda)]
    rp --> sw[Scoring worker] --> rp
    rp --> sink[Sink worker]
    api --> pg[(PostgreSQL)]
    sink --> pg
    pg --> dash[Fraud team dashboard]
    reg[(Model registry)] --> api
    reg --> sw
```

There are two ways in. A payments app calls the decisions API and waits for the answer. All other traffic goes through a stream: transactions go into Redpanda (a Kafka-compatible broker), a scoring worker decides on each one, and a sink worker stores the decisions in Postgres, where the dashboard's live feed reads them.

Both paths use exactly the same decision code. A test sends the same 130 payments through the API and through the stream and checks that the decision, probability, rule hits and reasons match.

**Nothing is lost or stored twice.** A worker only moves forward in the stream after its output is safe, and every message has an event id the database won't accept twice. The tests stop workers at different points, and one test kills a real scoring worker partway through 1,500 transactions. All 1,500 were stored exactly once. Bad messages go to a dead-letter topic with the reason instead of stopping the pipeline.

**Speed**, measured on one laptop with one scoring worker and 60 seconds per rate:

| Traffic | Send to stored, median | p95 |
|---|---|---|
| 10 per second | 24.7 ms | 48.1 ms |
| 100 per second | 30.4 ms | 55.7 ms |
| 200 per second | 34.8 ms | 69.4 ms |
| 50 per second with bursts to 200 | 35.1 ms | 77.8 ms |

All 21,600 transactions sent were stored. One thing that surprised us: with three workers on the same machine and no CPU limit, they fought over the cores and p95 jumped to 11.2 seconds. Capping each worker at 2 threads fixed it.

## The dashboard

The dashboard is for a fraud team. Analysts work the review queue, admins change policy and models. The top bar switches between PaySim and IEEE-CIS, and every page shows the chosen dataset's model and numbers.

<table>
  <tr>
    <td width="50%"><a href="docs/screenshots/02-overview.png"><img src="docs/media/overview.png" width="420" alt="Overview page"></a><br>Overview: the business figures, rates and drift status</td>
    <td width="50%"><a href="docs/screenshots/05-case-detail.png"><img src="docs/media/case-detail.png" width="420" alt="Case detail page"></a><br>Case detail: why a payment was flagged, and the verdict</td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/screenshots/03-live-feed.png"><img src="docs/media/live-feed.png" width="420" alt="Live feed page"></a><br>Live feed: decisions as they are made</td>
    <td width="50%"><a href="docs/screenshots/06-threshold-simulator.png"><img src="docs/media/threshold-simulator.png" width="420" alt="Threshold simulator page"></a><br>Threshold simulator: cost and workload at any threshold</td>
  </tr>
</table>

- **Overview:** fraud caught, money saved against the best rules, review rate, wrongful blocks, the decision mix over time and drift status.
- **Live feed:** transactions replayed through the real model one by one, with the true label beside each decision. PaySim also has guided scenarios and batch scoring of a CSV file.
- **Review queue and case pages:** why a payment was flagged (SHAP), the recipient's or card's history, similar past cases, and approve, decline or escalate with a required note.
- **Results:** PaySim v3, IEEE-CIS v1 and IEEE-CIS v2 side by side, with PR curves, cost against the best rules, and known against new cards for IEEE-CIS.
- **Model lab:** the leaderboard, ablations, version history and calibration.
- **Threshold simulator:** move the thresholds, the review cap or the costs and see cost, missed fraud and workload change.
- **Monitoring:** feature drift (PSI), operating rates and the retraining gate.
- **Settings:** policy, API keys, the audit log, system status and about.

The IEEE-CIS replay, review queue, case pages and simulator run only on a computer with the data. Kaggle's competition rules do not allow sharing the data or anything built from its rows, so the public demo shows IEEE-CIS's summary results only.

Screenshots of every page are in [docs/screenshots](docs/screenshots).

## Running it

You need Docker Desktop. From the project folder:

```bash
docker compose up --build
```

On a laptop with 8 GB of memory, use the lighter settings:

```bash
docker compose -f docker-compose.yml -f docker-compose.light.yml up --build
```

This starts Postgres, the API, Redpanda and the streaming workers, the dashboard and the payments app.

| | Address |
|---|---|
| Dashboard | http://localhost:5173 |
| Payments app | http://localhost:5174 |
| API docs | http://localhost:8000/docs |

| Account | Password | Can do |
|---|---|---|
| `analyst` | `analyst123` | Work the review queue, use the simulator, read every page except Monitoring, Model lab and API keys |
| `admin` | `admin123` | Also propose policy and threshold changes, switch model versions and manage API keys |
| `approver` | `approver123` | A second admin, to approve the policy changes `admin` proposes |

The trained models and demo data are in the repository, so nothing needs to be downloaded or retrained. To run without Docker, or to put it online, see [docs/DEPLOY.md](docs/DEPLOY.md).

### Calling the API

A payments app sends the transaction with an API key and an idempotency key, so a retry never creates a second decision:

```bash
curl -X POST http://localhost:8000/v1/decisions \
  -H "X-API-Key: fdk_demo_payments-app-local-key" \
  -H "Idempotency-Key: order-1001" \
  -H "Content-Type: application/json" \
  -d '{"transaction": {"step": 345, "type": "CASH_OUT", "amount": 256796.66,
       "nameOrig": "C468615094", "nameDest": "C117257548",
       "oldbalanceOrg": 305604.0, "newbalanceOrig": 48807.34,
       "oldbalanceDest": 99796.21, "newbalanceDest": 356592.88}}'
```

The response on a fresh start, abridged. The score depends on the recipient's history, so it changes as more payments arrive:

```json
{
  "decision": "STEP_UP",
  "summary": "Verification needed: the fraud score (0.0298) is above the step-up threshold (0.000316).",
  "reasons": [
    {"source": "model", "message": "The model reacted to a mismatch in the sender's balance after this transaction"},
    {"source": "model", "message": "The model reacted to this being a cash-out transaction"}
  ],
  "step_up": {"channel": "sms", "attempts_left": 3, "status": "pending"}
}
```

The demo key only exists in development and demo mode. Every other endpoint is listed at `/docs`.

<details>
<summary>All endpoints</summary>

The API has two parts. `/v1` is for payment apps: three endpoints, and each call needs an API key. `/ops` is for the dashboard. `GET /health` stays at the root for load balancers.

Every `POST /v1/decisions` must carry an `Idempotency-Key` header. The same key and body again returns the stored answer, without a second decision; the same key with a different body is refused with 409. Each client has a per-minute rate limit, reported in `X-RateLimit-*` headers.

| Endpoint | What it does |
|---|---|
| `POST /v1/decisions` | Rules plus model: returns APPROVE, STEP_UP or BLOCK with plain-language reasons. A STEP_UP opens a one-time-code challenge (6 digits, 5 minutes, 3 tries) |
| `GET /v1/decisions/{id}` | The decision and its current state |
| `POST /v1/decisions/{id}/verify` | The customer's code, or `{"abandoned": true}`. A correct code approves the payment and records it as legitimate. Too many wrong codes, or giving up, holds the payment and opens a case for an analyst |

The scoring endpoints under `/ops` are open. Everything else needs a token from `POST /ops/auth/login`, unless marked otherwise.

| Endpoint | What it does |
|---|---|
| `POST /ops/auth/login`, `GET /ops/auth/me` | Sign in; the signed-in user |
| `GET /ops/status` | Service status: model, database, monitoring. Open |
| `POST /ops/score` | Scores a raw transaction. The service works out the recipient-history features from stored transactions. Open |
| `POST /ops/explain` | The SHAP contribution of every input for one transaction given as model features. Open |
| `POST /ops/customer-choices`, `GET /ops/customer-choices` | Record the customer's proceed or cancel choice after a warning; list the choices. Open |
| `POST /ops/history` | Add earlier transactions to a recipient's history. Open |
| `GET /ops/overview`, `GET /ops/kpis` | The Overview page's figures and the business KPIs, each with its definition |
| `GET /ops/cases`, `GET /ops/cases/{id}` | Review queue and case detail |
| `POST /ops/cases/{id}/decision`, `POST /ops/cases/bulk-decision`, `POST /ops/cases/{id}/notes` | Approve, decline or escalate, with a mandatory note. The verdict becomes a training label |
| `POST /ops/labels`, `GET /ops/labels` | Outcomes learned after scoring, with their maturity |
| `GET /ops/audit`, `GET /ops/audit/export.csv` | Audit log |
| `GET /ops/monitoring/drift` | Drift reports |
| `GET /ops/models`, `GET /ops/models/active`, `POST /ops/models/rollback` | Registered model versions; the one serving; switch versions (admin) |
| `GET /ops/simulator/scores`, `POST /ops/thresholds/proposals` | Precomputed scores for the threshold simulator; record a threshold proposal in the audit log (admin) |
| `GET /ops/policy`, `/ops/policy/versions`, `/ops/policy/active.yaml` | The decision policy in force and every earlier version |
| `POST /ops/policy/preview`, `/ops/policy/proposals` | Price a change on the replayed transactions; propose it. Approve, reject and rollback are under `/ops/policy/proposals/{version}/…` and `/ops/policy/rollback` (admin) |
| `POST /ops/batch`, `GET /ops/batch/{id}/results.csv` | Score a CSV body (`Content-Type: text/csv`) of up to 10,000 rows, with an API key or a sign-in; download the decisions |
| `GET/POST /ops/api-keys`, `…/rotate`, `…/revoke` | API keys for payment clients (admin) |
| `GET /ops/results/metrics`, `/summary`, `/model_comparison`, `/explainability` | The recorded results behind the Model lab and Explainability pages. `metrics` is open |
| `GET /ops/results/validation-metrics`, `/ops/results/demo-sample` | The model v1 validation metrics (`models/legacy/`) and a random row of `data/demo/demo_sample.csv`, kept for the original demo. Open |
| `GET /ops/reports`, `GET /ops/reports/{dataset}/{name}` | The stage reports and figures for the Reports page |
| `WS /ops/stream` | Replays held-out transactions as a live feed at a chosen speed |
| `GET /ops/stream/decisions`, `GET /ops/stream/summary` | Decisions stored by the streaming workers, and their totals |

</details>

### Tests

```bash
pytest
```

188 tests, run on both SQLite and Postgres, plus the streaming kill test against a real Redpanda broker. GitHub Actions runs lint, the tests and the Docker build on every push. A separate reproduction check rebuilds every model v3 number from the saved models and fails if any differs by more than 1e-6.

<details>
<summary>Other test commands</summary>

```bash
pytest                    # those needing the PaySim data or a broker skip themselves if it is absent
pytest -m reproduction    # the model v3 reproduction gate (about 45 minutes)
ruff check .
python scripts/smoke_test.py      # starts a real server and walks the demo path

# Against Redpanda (docker compose up -d redpanda): kill a scoring worker mid-stream
FRAUD_TEST_KAFKA_BOOTSTRAP=127.0.0.1:19092 pytest -m kafka
# The whole suite on PostgreSQL instead of SQLite (its tables are dropped)
FRAUD_TEST_DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/fraud_test pytest
```

</details>

## Limitations

**The model leans on the simulator.** Its strongest inputs compare an account's balance before and after a payment. In the model v2 study, removing them dropped PR-AUC from 0.8632 to 0.5028. In PaySim that pattern comes from the simulator's bookkeeping, so these results are an upper bound for this dataset, not a forecast for real payments. On real card data (IEEE-CIS) the best model, v2, reaches a PR-AUC of 0.6542.

**The held-out days are not brand new.** Model v1 was tuned on them and v2 was scored on them. Model v3 made every choice on earlier days and scored them once, but they had been seen before.

**There are few frauds.** 822 frauds in the held-out period means wide intervals, so small differences mean little.

**"Delay-aware" is a mechanism, not a proven benefit.** The system retrains only on labels that have arrived, and a new model must beat the current one before it is used. On this data, label delays of up to three days made almost no difference, so we don't claim a gain.

**The speed numbers are from one laptop,** one run per setting, with everything on the same machine.

**The demos oversample fraud** so a short demo shows some. Rates on the live feed are not real-world rates.

More detail is in the [model card](docs/MODEL_CARD.md).

## Repository layout

<details>
<summary>Folders</summary>

```
src/fraud/          features, models, the decision service and the streaming workers
dashboard/          React dashboard
demo-app/           mock payments app
configs/            dataset settings (splits, costs, search spaces)
scripts/            model comparison, final test, monitoring, retraining
models/registry/    saved model versions
results/            every number, with the script that produced it
reports/paysim/     the analysis, stage by stage
docs/               deployment, model card, screenshots
```

</details>

Every number in this README is in `results/paysim/metrics.json` or `results/metrics.json`, next to the name of the script that produced it.

## Credits

Built by Anushka Saini. The first PaySim version began as a course project with Nihit Gautam. PaySim data by E. A. Lopez-Rojas, A. Elmir and S. Axelsson ([Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)).
