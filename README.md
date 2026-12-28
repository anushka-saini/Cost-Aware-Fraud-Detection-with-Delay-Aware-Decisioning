# Cost-Aware Fraud Detection with Delay-Aware Decisioning

A fraud detection system built on the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) mobile-money dataset (6.36 million transactions, 8,213 fraud). It goes past "the model got a good score" to the questions a fraud team would ask before trusting it:

- Were the numbers earned honestly, or tuned on the test set?
- Does the live service score a transaction the same way the evaluation did?
- A false alarm and a missed fraud do not cost the same. What should the system *do* with a score?
- What happens when fraud labels arrive late, or when the data drifts?
- Can an analyst see why a transaction was flagged, and act on it?

The repository has the modelling code, a scoring and operations API, an operations dashboard, and a record of three model versions, model v1 (first model), model v2 (leak-free model) and model v3 (tuned final model): what was wrong with the first one and how each later one was tested.

**Live demo:** not deployed yet. [docs/DEPLOY.md](docs/DEPLOY.md) has the steps.

![Model lab](docs/screenshots/08-model-lab.png)

## What it does

Every transaction gets a calibrated fraud probability and lands in one of three tiers:

| Tier | When | What happens |
|---|---|---|
| **ALLOW** | probability below 0.000316 | Goes through |
| **REVIEW** | 0.000316 up to 0.71 | Opens a case for an analyst |
| **BLOCK** | 0.71 and above | Stopped automatically |

The thresholds come from a cost model with three stated assumptions: a missed fraud costs its amount, wrongly blocking a legitimate payment costs 5, and sending a transaction to review costs 1. These are illustrative values, not real business costs, and the dashboard's simulator lets you change them.

The review threshold looks tiny because fraud is rare (0.07% of transactions) and missing one costs far more than a review. It is exactly 10^-3.5.

A payment app calling the decisions API (`POST /v1/decisions`) gets the same tiers as payment decisions: ALLOW becomes **APPROVE**, REVIEW becomes **STEP_UP** (the customer confirms with a one-time code before the payment goes through) and BLOCK stays **BLOCK**. A small set of business rules runs next to the model, for example a blocked-recipient list or a single-payment limit. A rule can only make a decision stricter, never relax what the model decided. The rules live in a versioned policy that two different admins must agree on before it changes. The model and its thresholds are not part of the policy and do not change with it.

## Results: model v1 → v2 → v3

All three versions on the same held-out period, days 14 to 16: 1,202,642 transactions, 822 fraud. Intervals are 95%, from 200 bootstrap resamples.

| Version | Model | PR-AUC [95% CI] | Total cost | Fraud let through | Legitimate reviewed | Wrongful blocks |
|---|---|---|---|---|---|---|
| Model v1 (not honest) | Random Forest | 0.8335 [0.8085, 0.8546] | 47,547 | 0 | 3.93% | 23 |
| Model v2 | LightGBM, 5 seeds | 0.8632 [0.8384, 0.8835] | 33,744 | 0 | 2.79% | 3 |
| **Model v3 (deployed)** | **Tuned LightGBM, 5 seeds** | **0.8730 [0.8474, 0.8927]** | **32,586** | **0** | **2.69%** | **3** |

- **Model v1's numbers were too good.** Its class weights and thresholds were chosen by looking at the held-out days. They are kept for the record, not for comparison.
- **Model v2 redid everything properly:** models trained on days 5–7, settings chosen on days 8–10, calibration and thresholds on days 11–13, and the held-out days scored once.
- **Model v3 beat model v2 on the held-out test.** PR-AUC +0.0098 (95% CI +0.0057 to +0.0149) and cost −1,158 (95% CI −1,286.1 to −1,026.9), both from paired bootstrap tests. The rule for replacing model v2 was written into the script before the held-out days were scored: model v3 had to be significantly better on PR-AUC and not significantly more expensive. The script refuses to run a second time.
- **For scale:** blocking nothing would have cost 1,362,518,395.67 on these days, and reviewing every transaction 1,202,642.

### Against hand-written rules

A fraud team without a model would start with rules, so model v3 is also compared with four simple ones. They were designed on days 5–10 only; days 11–13 and 14–16 are only scored.

| Days 14–16 | Total cost | Fraud let through | Recall | Review rate | Block rate |
|---|---|---|---|---|---|
| PaySim's own flag (`isFlaggedFraud`) | 1,357,626,202.58 | 821 | 0.12% | 0.00% | 0.000% |
| Transfer or cash-out of the whole balance (blocks) | 180,000,000.00 | 19 | 97.69% | 0.00% | 0.067% |
| Transfer or cash-out of 228,093.63 or more (reviews) | 28,322,059.20 | 295 | 64.11% | 16.40% | 0.000% |
| Rule engine: all three (best rule on days 5–10) | 196,675.00 | 1 | 99.88% | 16.35% | 0.067% |
| **Model v3** | **32,586.00** | **0** | **100.00%** | **2.71%** | **0.053%** |

The whole-balance rule is strong for the same reason the model is: it reads the simulator's balance bookkeeping. Of the 19 frauds it misses, 18 are transfers of exactly 10,000,000 from a larger balance and one has an amount of 0. Against the best rule, model v3 saves 164,089 on these days; against reviewing everything, 1,170,056. Source: `rule_baselines` (`scripts/rule_baselines.py`).

Every number in this README is in [results/metrics.json](results/metrics.json), next to the name of the script that produced it.

### How model v3 was chosen (days 5–13 only)

Nothing below looked at the held-out days.

**1. One change at a time to model v2.** More training days, weighting by amount, and new recipient features were each tried on days 11–13. None helped significantly, so model v3 kept model v2's data setup.

**2. A leaderboard.** Each model was tuned with Optuna on folds inside days 5–10, trained with 5 seeds, and compared on days 11–13. "Better" and "worse" need a paired bootstrap win that survives a Holm correction for the number of models; anything else is "comparable".

| Model | PR-AUC on days 11–13 [95% CI] | Day-13 cost | vs tuned LightGBM | vs model v2 |
|---|---|---|---|---|
| CatBoost | 0.8822 [0.8664, 0.9018] | 9,691 | comparable | better |
| **LightGBM, tuned (model v3)** | **0.8820 [0.8663, 0.9019]** | **9,826** | reference | better |
| XGBoost | 0.8798 [0.8644, 0.9004] | 18,380 | comparable | better |
| Model v2 as deployed | 0.8749 [0.8588, 0.8945] | 10,264 | worse | reference |
| Stacked ensemble (judged on day 13 only) | 0.8728 [0.8339, 0.9076] | 11,735 | comparable | better |
| MLP | 0.8529 [0.8341, 0.8764] | 32,805 | worse | worse |
| FT-Transformer | 0.8432 [0.8239, 0.8701] | 397,721 | worse | worse |
| ResNet-MLP | 0.8256 [0.8037, 0.8514] | 20,330 | worse | worse |
| Random Forest | 0.8008 [0.7771, 0.8281] | 20,448 | worse | worse |
| Logistic regression | 0.7838 [0.7598, 0.8113] | 51,459 | worse | worse |
| TabM | 0.6713 [0.6418, 0.6990] | 68,860 | worse | worse |
| Autoencoder (no labels) | 0.0541 [0.0462, 0.0628] | 397,876 | worse | worse |

Day-13 cost is an extra out-of-sample check: calibration and thresholds fitted on days 11–12, cost measured on day 13. CatBoost and XGBoost were not significantly better than LightGBM, so the simpler, already-deployed model family stayed.

**3. Calibration and thresholds** were chosen on days 11–13. Platt scaling was used. Isotonic calibration was rejected by a rule written down first: its safety margin on day 13 was only ×1.54, short of the ×2 required. The thresholds are the ones with the lowest worst-case cost if the probabilities are off by up to a factor of two either way. Every score could shrink by ×2.17 (in odds) before the next fraud would slip under the review threshold.

The dashboard's **Model lab** page shows all of this with intervals, PR and ROC curves, and a calibration plot.

## Limitations

Read these before quoting any number above. The [model card](docs/MODEL_CARD.md) puts the intended use, the data, the metrics with their intervals and the failure modes on one page.

- **The model leans on a property of the simulator.** The strongest inputs compare an account's balance before and after a transaction. In the model v2 study, removing them dropped PR-AUC from 0.8632 to 0.5028, and 38.58% of legitimate traffic would have needed review. In PaySim that relationship comes from the simulator's own bookkeeping. These results are an upper bound for this dataset, not an estimate for real payments. See [results/no_balance_features/summary.md](results/no_balance_features/summary.md).
- **The held-out days are not brand new.** Model v1 was tuned on them and model v2 was scored on them. Model v3 made every choice on earlier days and scored them once, but they had been seen before.
- **Few frauds.** 822 frauds in the held-out period means wide intervals; small differences mean little.
- **"Delay-aware" is a mechanism, not a measured benefit.** The system retrains only on matured labels and puts each new model through a champion/challenger test. In the model v2 study, label delays of up to three days made almost no difference on this data, so no benefit is claimed. See [results/rolling_retraining/summary.md](results/rolling_retraining/summary.md). The job works with model v3: run as of day 16, it retrained model v3's settings on days 5–10 and the gate kept model v3 (PR-AUC on days 11–13: 0.8827 against 0.8820, difference +0.0006, 95% CI −0.0023 to +0.0039). Source: `retraining_gate` (`scripts/retrain.py`).
- **The autoencoder is a monitor, not a detector.** Used as a fraud score it reaches a PR-AUC of only 0.0541 on days 11–13. Since model v3 it only feeds monitoring, where it tracks the share of unusual transactions.
- **The model is fragile to drift in the features it relies on.** Adding 500 or more to the two balance-error features lets 113 of the 822 held-out frauds through. Monitoring raises an alert in that case; it does not prevent it. See [results/monitoring/summary.md](results/monitoring/summary.md).
- **The review threshold is near a cost cliff.** It survives the probabilities being off by ×2.17, but a bigger shift is very expensive. The simulator shows this directly.
- **The cost values are illustrative**, not real business costs.
- **Docker is not yet verified end to end.** `docker-compose.yml`, the Dockerfiles and a CI job that starts the whole stack on PostgreSQL are written, but Docker does not start on this laptop. The API itself has been run on PostgreSQL 17 with 1, 2 and 4 worker processes (the speed test below), using the same start-up steps as the container.
- **Speed was measured on one laptop.** See [Speed](#speed). Each setup was run once, with the test client on the same machine, so the numbers move a lot from run to run.
- **The live demo oversamples fraud** so that a short demo contains some. Rates on the live-feed page are not the model's real rates.

## Speed

`POST /score/raw` with model v3, measured by `scripts/benchmark_api.py` on the development laptop (12 logical cores, plugged in). Every request does the whole job: recipient-history lookup, the 16 inputs, five models, calibration, the tier, SHAP reasons when flagged, and the database writes. Each setup starts from a fresh database.

| Setup | Median, one request at a time | 95th percentile | 8 clients at once: median | Requests per second (8 clients) |
|---|---|---|---|---|
| 1 worker, SQLite | 20.2 ms | 35.3 ms | 88.0 ms | 79.3 |
| 1 worker, PostgreSQL | 24.5 ms | 45.0 ms | 142.9 ms | 50.8 |
| 2 workers, PostgreSQL | 15.0 ms | 25.4 ms | 81.8 ms | 79.6 |
| 4 workers, PostgreSQL | 19.0 ms | 33.6 ms | 104.9 ms | 62.4 |

Model v3 is several times faster than model v2 was (81.7 ms at the median, one worker on SQLite), mostly because it has no autoencoder in the scoring path. More workers did not clearly help here: the test client and the database run on the same laptop and compete for the same cores, and one run per setup is not enough to separate the setups. Source: `api_latency` (model v2: `api_latency_previous`).

Measuring this found a bug, now fixed: the first explanation after a start imports SHAP (about 5 seconds), and it used to do that while holding SQLite's write lock, so other requests failed with "database is locked".

### Streaming

Time from the traffic generator sending a transaction to the sink worker storing its decision in PostgreSQL, through Redpanda and one scoring worker, measured by `python -m fraud.streaming measure --record` inside the Docker stack with the light settings, 60 seconds per rate:

| Traffic | Transactions | Median | 95th percentile | 99th percentile | Slowest |
|---|---|---|---|---|---|
| Steady, 10 per second | 600 | 24.7 ms | 48.1 ms | 60.6 ms | 80.5 ms |
| 50 per second with bursts up to 200 | 3,000 | 35.1 ms | 77.8 ms | 125.0 ms | 250.4 ms |
| Steady, 100 per second | 6,000 | 30.4 ms | 55.7 ms | 81.9 ms | 137.1 ms |
| Steady, 200 per second | 12,000 | 34.8 ms | 69.4 ms | 99.4 ms | 143.2 ms |

Every transaction was stored. The scoring cost per transaction falls as traffic rises (median 14.74 ms at 10 per second, 3.53 ms at 200), because the worker scores whatever has arrived as one batch. Source: `streaming_latency` in `results/paysim/metrics.json`.

Two settings mattered. The workers first waited up to a second to fill a batch, which added that wait to most decisions; they now take what has arrived and go. And LightGBM uses every core by default, so three scoring workers on one machine fought over the CPU and fell far behind; the workers now run with `OMP_NUM_THREADS=2`.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (scripts/)"]
        raw[PaySim CSV] --> feat[fraud.features]
        feat --> proto["Model selection<br/>days 5–13 only;<br/>held-out scored once"]
        proto --> reg[(Model registry<br/>models/registry)]
        proto --> res[(results/metrics.json)]
    end
    subgraph Service["API (fraud.service)"]
        api[FastAPI] --> fs[(Feature store<br/>transactions table)]
        api --> scorer["fraud.serving.Scorer<br/>5 models → calibrator → tier"]
        api --> db[(assessments, cases,<br/>audit log, labels)]
    end
    reg --> scorer
    feat -. same feature code .-> api
    res --> api
    pay[Payment system] -- "POST /score/raw" --> api
    dash[React dashboard] -- "REST + WebSocket" --> api
    db -- matured labels --> retrain[scripts/retrain.py]
    retrain -- "champion / challenger" --> reg
    reg -. novelty detector .-> mon[scripts/monitoring.py]
```

There is one definition of every feature and one scoring path. The evaluation scripts and the API both call `fraud.features` and `fraud.serving.Scorer`, and `tests/test_parity.py` replays held-out transactions through the live API and checks the probabilities match the offline ones. The first version of this project had the API sending 14 features to a 17-feature model and returning a confident 0% for obvious fraud; this test is what would have caught it.

The API loads the newest registered model when it starts. With several worker processes, each one follows the version the database marks as active, so a rollback reaches every worker within 10 seconds.

### Streaming pipeline

The payments app calls the API and waits for its answer. The whole company's traffic goes through a stream instead (`src/fraud/streaming`):

```mermaid
flowchart LR
    gen["traffic generator<br/>10–200 per second, bursts"] -- transactions --> rp[(Redpanda)]
    rp -- transactions --> sw["scoring worker<br/>rules, model, thresholds"]
    sw -- decisions --> rp
    rp -- decisions --> sk[sink worker]
    sk --> pg[(PostgreSQL<br/>stream_decisions, cases)]
    pg --> feed[Dashboard live feed]
    sw -. bad messages .-> dlq[(dead-letter topics)]
    sk -. bad messages .-> dlq
```

- **Same decisions as the API.** The scoring worker calls the same functions as `POST /v1/decisions`: recipient history, features, model, calibration, policy rules and thresholds. `tests/test_streaming.py` sends the same 130 transactions both ways and checks that the decision, probability, rule hits, reasons and summary are identical.
- **Nothing lost or stored twice.** A worker commits its position in a topic only after its output is safe (decisions acknowledged by the broker, or rows committed to the database). After a crash the last batch is processed again, and the database ignores what it already has: every message carries an event id, and the transaction and decision tables are unique on it. The tests stop the scoring worker at two points and the sink at one, and `tests/test_streaming_kafka.py` kills a real scoring worker process in the middle of 1,500 transactions against Redpanda.
- **Failures.** Database or broker errors are retried with a pause; if they continue, the worker exits without committing and Docker restarts it. A message that cannot be read, or that fails on its own, goes to `transactions.dead-letter` or `decisions.dead-letter` with the reason, and the rest of the batch carries on.
- **Order.** Messages are keyed by recipient, so one recipient's payments are scored in order and each sees the history before it.
- **Step-up.** In the stream there is no customer to type a code, so the sink uses the replay's label: a legitimate customer passes the check, and a fraudulent one does not, which holds the payment and opens a case in the review queue.

## Running it

**With Docker (one command).** You need Docker Desktop. From the project folder:

```bash
docker compose up --build
```

Then open http://localhost:5173. This starts PostgreSQL, the API with two workers, the dashboard, the payments app (http://localhost:5174) and the streaming pipeline, in demo mode. On a machine with 8 GB of memory, use the light settings: one API worker, less memory for Redpanda and 10 transactions per second:

```bash
docker compose -f docker-compose.yml -f docker-compose.light.yml up --build
```

[docs/DEPLOY.md](docs/DEPLOY.md) explains it and how to put it online.

**Without Docker.** You need Python 3.12 and Node.js 20 or later. The trained models, the demo data and all result files are in the repository, so nothing needs to be downloaded or retrained.

```bash
git clone https://github.com/anushka-saini/Cost-Aware-Fraud-Detection-with-Delay-Aware-Decisioning.git
cd Cost-Aware-Fraud-Detection-with-Delay-Aware-Decisioning

python -m venv fraud_env
fraud_env\Scripts\activate          # macOS / Linux: source fraud_env/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Start the API (from the project root):

```bash
uvicorn fraud.service.app:app --port 8000
```

On first start it creates a SQLite database at `api/fraud.db`, three demo accounts, the starting decision policy and a demo API key, and loads the demo recipients' history. Interactive API docs are at http://127.0.0.1:8000/docs.

Start the dashboard (second terminal):

```bash
cd dashboard
npm install
npm run dev
```

Open http://localhost:5173 and sign in:

| Account | Username | Password | Sees |
|---|---|---|---|
| Analyst | `analyst` | `analyst123` | Overview, live feed, review queue, simulator, explainability, audit log, status, about |
| Admin | `admin` | `admin123` | All of that, plus monitoring, the model lab, threshold proposals, model rollback, policy changes and API keys |
| Second admin | `approver` | `approver123` | The same as admin. Use it to approve a policy change that `admin` proposed |

Go to **Live feed**. With Docker it shows the streaming pipeline's decisions as they are stored (**Company traffic**). Without a broker, choose **Demo replay** and press **Start**: the API replays held-out transactions to your browser. Transactions sent to review appear in the **Review queue**.

**Demo payments app.** A small mock wallet in `demo-app/` that pays through the decisions API with the demo API key, so you can see APPROVE, STEP_UP (with a simulated text-message code) and BLOCK from the customer's side. With the API running:

```bash
python -m http.server 5174 --bind 127.0.0.1 --directory demo-app
```

Open http://127.0.0.1:5174. The five ready-made payments are real held-out transactions; `python scripts/build_demo_app_data.py` picks them again from `api/data/replay.csv`. The app shows a banner saying the data is simulated, and the code is shown on screen because the API puts it in the response in development and demo mode (`FRAUD_OTP_REVEAL_CODE=false` turns that off; production refuses to turn it on).

**Streamlit backup demo:** `streamlit run app.py` with the API running. It is a single scoring form with the same five demo scenarios as the dashboard, kept as a fallback. Set `FRAUD_API_URL` to point it at a deployed API.

### Tests

```bash
pytest                    # those needing the PaySim data or a broker skip themselves if it is absent
pytest -m reproduction    # the model v3 reproduction gate (about 45 minutes)
ruff check src scripts tests app.py
python scripts/smoke_test.py      # starts a real server and walks the demo path

# Against Redpanda (docker compose up -d redpanda): kill a scoring worker mid-stream
FRAUD_TEST_KAFKA_BOOTSTRAP=127.0.0.1:19092 pytest -m kafka
# The whole suite on PostgreSQL instead of SQLite (its tables are dropped)
FRAUD_TEST_DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/fraud_test pytest
```

## The dashboard

| Page | What it is for |
|---|---|
| **Overview** | Business figures (fraud loss prevented, money waiting in the queue, step-up rate and how many codes were entered correctly, false-block rate, analyst workload, 95th-percentile decision time, each with how it is counted), volumes with trend lines, block and review rates, queue size, drift status, and the cost model v3 avoided on the held-out days against the best hand-written rule and against reviewing everything |
| **Live feed** | Held-out transactions replayed through the real scoring path over a WebSocket, under a banner saying fraud is oversampled |
| **Review queue** | The analyst's main screen: sort, filter, bulk actions, keyboard shortcuts |
| **Case detail** | The score, a SHAP waterfall, plain-English reasons, the recipient's history, similar cases, mandatory notes, audit trail |
| **Batch scoring** | Upload a CSV of transactions and get a decision and reasons for every row, with a summary against the file's fraud labels if it has them, and a results CSV |
| **Threshold simulator** | Move the thresholds and the cost assumptions and see cost, missed fraud and workload recomputed instantly |
| **Explainability** | Which inputs matter overall, five real held-out transactions explained step by step (including two the model got wrong or nearly wrong), and where model v3 catches fraud by transaction type and amount quartile |
| **Monitoring** | PSI by feature and period, operating-rate bands, the novelty share, the drift stress test, champion/challenger history |
| **Model lab** | Model v1 → v2 → v3, the held-out test, the leaderboard with intervals, the rule baselines, PR, ROC and calibration curves, and the retraining gate's latest decision. The model v2 study is kept under its own tab, marked superseded |
| **Reports** | The pipeline's stage reports, the full write-up and the model card, read from `reports/<dataset>/` |
| **Policy** | The rules in force, the read-only model thresholds and the cost assumptions; propose a change, preview its effect on 5,200 replayed transactions, approve or reject it as a second admin, and restore an earlier version |
| **API keys** | Admin only. Create, rotate and revoke the keys payment clients use for the decisions API |
| **Audit log** | Every decision, flag, sign-in, model change and threshold proposal; searchable, exportable |
| **System status** | Model version, database, monitoring and service health |
| **About** | What the project does, how it was tested, its limitations |

The top bar has search (a case number or an account), monitoring alerts, the model version, a light/dark switch and a presentation mode that enlarges everything for a projector. Ctrl+K opens a command palette. An admin can *propose* thresholds from the simulator; a proposal is written to the audit log and never changes production.

Screenshots of every page are in [docs/screenshots](docs/screenshots).

## The API

Scoring endpoints are open, as a payment system would call them. Everything else needs a token from `POST /auth/login`.

| Endpoint | What it does |
|---|---|
| `POST /score/raw` | Scores a raw transaction. The service computes the recipient-history features itself from stored transactions. |
| `POST /score` | Scores pre-computed features (the original request format, still accepted) |
| `POST /explain` | SHAP contribution of every input for one transaction |
| `POST /confirm-decision` | Records the customer's proceed / cancel choice after a warning |
| `GET /cases`, `GET /cases/{id}` | Review queue and case detail |
| `POST /cases/{id}/decision` | Approve, decline or escalate, with a mandatory note. The verdict becomes a training label. |
| `WS /stream` | Replays held-out transactions as a live feed at a chosen speed |
| `GET /simulator/scores` | Precomputed scores for the threshold simulator |
| `POST /thresholds/proposals` | Admin only. Records a proposal in the audit log. |
| `GET /monitoring/drift`, `GET /overview` | Drift reports and KPIs |
| `GET /results/model_comparison`, `GET /explainability` | The Model lab and Explainability data, read from `results/metrics.json` |
| `GET /models`, `POST /models/rollback` | Registered model versions; switch the serving version (admin) |
| `GET /audit`, `GET /audit/export.csv` | Audit log |
| `POST /labels`, `GET /labels` | Outcomes learned after scoring, with their maturity |
| `GET /status`, `GET /health` | Service status (model, database, monitoring); health check |

### Decisions API for payment clients

Payment clients authenticate with an API key in the `X-API-Key` header (an admin creates one on the **API keys** page). Every request to `POST /v1/decisions` must carry an `Idempotency-Key` header: sending the same key and body again returns the stored answer instead of a second decision, and the same key with a different body is refused with 409. Each client has a per-minute rate limit, reported in `X-RateLimit-*` headers.

| Endpoint | What it does |
|---|---|
| `POST /v1/decisions` | Rules plus model: returns APPROVE, STEP_UP or BLOCK with plain-language reasons. A STEP_UP opens a one-time-code challenge (6 digits, 5 minutes, 3 tries) |
| `GET /v1/decisions/{id}` | The decision and its current state |
| `POST /v1/decisions/{id}/verify` | The customer's code, or `{"abandoned": true}`. A correct code approves the payment and records it as legitimate; too many wrong codes or giving up holds it and opens a case for an analyst |
| `POST /v1/batch` | A CSV body (`Content-Type: text/csv`), up to 10,000 rows; an API key or a signed-in user. `GET /v1/batch/{id}/results.csv` downloads the decisions |
| `GET /v1/kpis` | The Overview page's business figures, each with its definition |
| `GET /v1/policy`, `/v1/policy/versions`, `/v1/policy/active.yaml` | The policy in force and every earlier version |
| `POST /v1/policy/preview`, `/v1/policy/proposals` | Price a change on the replayed transactions; propose it. Approve, reject and rollback are under `/v1/policy/proposals/{version}/…` and `/v1/policy/rollback` (admin) |
| `GET/POST /v1/clients`, `…/rotate`, `…/revoke` | API keys (admin) |
| `GET /reports`, `GET /reports/{dataset}/{name}` | The stage reports and figures for the Reports page |

In development the API registers a demo client whose key is `fdk_demo_payments-app-local-key`; a production deployment never registers it. An example (the response is abridged):

```bash
curl -X POST http://127.0.0.1:8000/v1/decisions -H "X-API-Key: fdk_demo_payments-app-local-key" -H "Idempotency-Key: order-1001" -H "Content-Type: application/json" -d "{\"transaction\": {\"step\": 345, \"type\": \"CASH_OUT\", \"amount\": 256796.66, \"nameOrig\": \"C468615094\", \"nameDest\": \"C117257548\", \"oldbalanceOrg\": 305604.0, \"newbalanceOrig\": 48807.34, \"oldbalanceDest\": 99796.21, \"newbalanceDest\": 356592.88}, \"client_reference\": \"order-1001\"}"
```

```json
{
  "decision": "STEP_UP",
  "summary": "Verification needed: the fraud score (0.0414) is above the step-up threshold (0.000316).",
  "reasons": [
    {"source": "model", "code": "model", "message": "The model reacted to a mismatch in the sender's balance after this transaction"},
    {"source": "model", "code": "model", "message": "The model reacted to this being a cash-out transaction"},
    {"source": "model", "code": "model", "message": "The model reacted to the transaction amount"}
  ],
  "rule_hits": [],
  "model": {"name": "fraud_scorer", "version": "v3", "tier": "REVIEW"},
  "step_up": {"channel": "sms", "attempts_left": 3, "verify_url": "/v1/decisions/d-41ab2f43c2044719b925/verify", "status": "pending"},
  "status": "step_up_pending"
}
```

The score for the same payment depends on the recipient's history at that moment, so a repeat on a different database can give a different score.

Model v3 has no anomaly detector in its scoring path, so `anomaly_score` is `null` in its responses. The field is still sent, so clients see the same response shape for every model version.

```bash
curl -X POST http://127.0.0.1:8000/score/raw -H "Content-Type: application/json" -d "{\"step\": 340, \"type\": \"TRANSFER\", \"amount\": 250000, \"nameOrig\": \"C1\", \"nameDest\": \"C2\", \"oldbalanceOrg\": 250000, \"newbalanceOrig\": 0, \"oldbalanceDest\": 0, \"newbalanceDest\": 0}"
```

## The analysis pipeline (any dataset)

The analysis runs as ten stages, each answering one question and writing its numbers to `results/<dataset>/metrics.json` and its report to `reports/<dataset>/NN_<stage>.md`. All settings live in `configs/<dataset>.yaml` (split, folds, costs, search spaces, final-test rule).

| stage | question |
|---|---|
| 01 audit | What is in the data, what is broken, which period is usable? |
| 02 splits | Which days train, tune, calibrate and test? (frozen once approved) |
| 03 features | What inputs, built only from the past? (a prefix rebuild proves it) |
| 04 baselines | What do hand-written rules and trivial policies achieve? |
| 05 models | Which model families, tuned fairly on the same folds? |
| 06 decisions | Calibration and REVIEW/BLOCK thresholds, chosen without the test period |
| 07 final test | Run once, under a rule written before it |
| 08 robustness | Drift, stress, which inputs matter, label delay |
| 09 explain | What the model relies on and where it fails |
| 10 package | Model bundle and model card |

```bash
fraud list                                  # datasets and their mode
fraud run --dataset paysim --all            # every stage; unchanged stages are skipped
fraud run --dataset paysim --stage 05       # one stage (--force to rerun)
fraud report --dataset paysim               # reports/paysim/REPORT.md from the ten stage reports
fraud reproduce --dataset paysim            # the model v3 reproduction gate (about 45 minutes on 12 cores)
```

Datasets plug in through adapters (`src/fraud/adapters/`) that map them to one schema (time, amount, label, and optionally type, sender, recipient, balances). Features that need a missing column switch themselves off. **PaySim is frozen**: its config runs in `mode: frozen`, so stages 05–07 load model v3's saved models and check every recorded model v3 number to within 1e-6 instead of training anything (`reports/paysim/REPRODUCTION.md`). New datasets (`configs/ieee_cis.yaml`, `configs/sparkov.yaml`) run in research mode; their protocol is marked `protocol_status: proposed` and stage 02 will not freeze it until it is approved after the audit. If a dataset's files are missing, the command prints the exact download command.

## Reproducing the results

The PaySim data is too large for the repository. Download it from Kaggle to `data/raw/transaction_data.csv`. The scripts build the features from that file when no cached feature table exists. The model comparison also needs the research extras (Optuna, XGBoost, CatBoost, TabM). Then, for model v3:

```bash
pip install -e ".[dev,research]"
python scripts/verify_features.py               # features rebuilt from raw match the cache
python scripts/model_comparison.py ladder              # one change at a time to model v2 (days 11-13)
python scripts/model_comparison.py cost-check
python scripts/model_comparison.py recipient-check
python scripts/model_comparison.py tune lightgbm catboost xgboost random_forest logreg mlp resnet ft_transformer tabm
python scripts/model_comparison.py compare             # leaderboard, stacking, paired tests
python scripts/calibration_and_thresholds.py                     # calibration and thresholds on days 11-13
python scripts/final_test.py                     # the one-time held-out test (refuses to run twice)
python scripts/register_final_model.py                   # only registers model v3 if it won the held-out test
python scripts/register_novelty_detector.py
python scripts/monitoring.py
python scripts/build_simulator_data.py
python scripts/pr_roc_curves.py                     # curves for the Model lab page
python scripts/explainability.py             # feature importance and the demo scenarios
python scripts/record_first_results.py            # model v1's original figures, for the history table
python scripts/rule_baselines.py                # hand-written rules, designed on days 5-10
python scripts/breakdown_by_type_and_amount.py                  # held-out result by type and amount (describes, tunes nothing)
python scripts/retrain.py --as-of-day 16 --maturity-days 2    # retraining job and its champion/challenger gate
python scripts/benchmark_api.py                 # speed; add --workers 4 --database-url postgresql://... for several workers
```

The model v2 study's scripts (`evaluation_protocol.py`, `autoencoder.py`, `rolling_retraining.py`) are still in `scripts/` and their results are still in `results/`. Tuning takes most of a day on a laptop.

## What's in the repo

```
├── configs/                   One YAML per dataset: split, costs, search spaces, final-test rule; service/ holds the starting decision policy
├── src/fraud/                 Shared package
│   ├── cli.py, stages/        The `fraud` command and the ten stages
│   ├── pipeline/, adapters/   Stage plumbing (config, reproduction checks); dataset adapters
│   ├── generic_features.py    Past-only card/merchant history features for any dataset
│   ├── features.py            Feature engineering: one batch path, one online path, same formulas
│   ├── protocol.py            The evaluation protocol and the threshold rule
│   ├── evaluation.py          PR-AUC, bootstrap, paired tests, Holm correction, cost model
│   ├── tuning.py, nets.py     Optuna search; the neural network models
│   ├── models.py, autoencoder.py, calibration.py
│   ├── serving.py             Scorer: features → models → calibrator → tier → explanation
│   ├── monitoring.py, labels.py, registry.py, reporting.py
│   └── service/               FastAPI app: routes, database, auth, live feed, decisions API, policy, batch scoring
├── scripts/                   The models v1–v3 scripts that wrote the frozen record (see scripts/README.md)
├── tests/                     169 tests, including train/serve parity and the model v3 reproduction gate
├── dashboard/                 React + TypeScript + Tailwind operations dashboard
├── demo-app/                  A mock payments app that calls the decisions API
├── results/                   metrics.json (the frozen models v1–v3 record); results/<dataset>/ from the pipeline
├── reports/<dataset>/         Stage reports, REPORT.md, MODEL_CARD.md (model v1 reports in reports/archive/)
├── models/registry/           The registered model bundles the service loads (v2, v3, novelty detector)
├── migrations/                Alembic database migrations
├── notebooks/archive/      The original analysis (01–07), kept as a record
├── docs/                      Screenshots, the demo script and the deployment guide
└── app.py                     Streamlit backup demo
```

Superseded material is kept and marked: every model v1 notebook carries an archive banner, model v2's monitoring reports are in `results/monitoring/superseded/`, and the model v2 study has its own tab in the Model lab.

## How this was built

Built with Python, pandas, scikit-learn, LightGBM, CatBoost, XGBoost, PyTorch, Optuna, SHAP, FastAPI, SQLAlchemy, Alembic, React, TypeScript, Vite, Tailwind CSS, TanStack Query and Table, Radix UI and Recharts.

## Data credits

- PaySim: Lopez-Rojas, Elmir and Axelsson, *PaySim: A financial mobile money simulator for fraud detection* (2016).
- Credit card fraud dataset (used in notebook 06, `notebooks/archive/`): Machine Learning Group, Université Libre de Bruxelles.
