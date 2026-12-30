# Deploying the fraud detection system

There are two ways to run the whole system:

1. **On your own computer** with Docker: one command.
2. **As a public demo** on the internet: the API and its database on Render, the dashboard on Vercel. Both have free plans and both sign in with GitHub.

Nothing here needs a credit card.

---

## 1. On your own computer

You need Docker Desktop. From the project folder:

```bash
docker compose up --build
```

On a machine with 8 GB of memory, add the light settings (one API worker, 256 MB for Redpanda, 10 transactions per second):

```bash
docker compose -f docker-compose.yml -f docker-compose.light.yml up --build
```

The first build takes a while (it installs Python and builds the dashboard). When it is ready:

| What | Address |
|---|---|
| Dashboard | http://localhost:5173 |
| API | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |
| Service status | http://localhost:8000/ops/status |
| Payments app | http://localhost:5174 |
| Kafka address for local tools | 127.0.0.1:19092 |

This starts these containers:

- **db**: PostgreSQL 16. Data is kept in a Docker volume, so it survives a restart.
- **api**: the FastAPI service with two worker processes. Before the workers start, it applies the database migrations and runs the one-time setup (tables, demo users, model versions, demo history).
- **frontend**: the dashboard.
- **payments-app**: the mock wallet in `demo-app/`, which calls the decisions API with the demo key.
- **redpanda**: a Kafka-compatible broker in one container. Its topics are `transactions`, `decisions` and a dead-letter topic for each.
- **traffic**: replays held-out transactions into `transactions` (`FRAUD_TRAFFIC_RATE`, default 50 per second, with bursts up to 200).
- **scoring-worker**: reads `transactions`, decides each one exactly as `POST /v1/decisions` would, writes `decisions`.
- **sink-worker**: writes the decisions, and a case for each held payment, to PostgreSQL. The dashboard's live feed reads them from there.

To run more scoring workers: `docker compose up -d --scale scoring-worker=3` (the topics have 3 partitions, so more than 3 would sit idle).

It runs in demo mode, so the login page shows the demo accounts (`analyst` / `analyst123` and `admin` / `admin123`).

To stop it: `Ctrl+C`, then `docker compose down`. To also delete the database: `docker compose down -v`.

### Without Docker

You need Python 3.12 and Node.js 20 or later. The trained models, the demo data and all result files are in the repository, so nothing needs to be downloaded or retrained.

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

Open http://localhost:5173 and sign in as `analyst` / `analyst123`, `admin` / `admin123` or `approver` / `approver123` (a second admin, to approve a policy change that `admin` proposed).

Go to **Live feed**. Without a broker, choose **Demo replay** and press **Start**: the API replays held-out transactions to your browser. Transactions sent to review appear in the **Review queue**.

The demo payments app (third terminal, with the API running):

```bash
python -m http.server 5174 --bind 127.0.0.1 --directory demo-app
```

Open http://127.0.0.1:5174. The five ready-made payments are real held-out transactions; `python scripts/build_demo_app_data.py` picks them again from `api/data/replay.csv`. The app shows a banner saying the data is simulated, and the code is shown on screen because the API puts it in the response in development and demo mode (`FRAUD_OTP_REVEAL_CODE=false` turns that off; a production deployment outside demo mode refuses to turn it on).

The Streamlit backup demo: `pip install -e ".[demo]"`, then `streamlit run demos/streamlit_app.py` with the API running. It is a single scoring form for a raw transaction, with the same five demo scenarios as the dashboard. Set `FRAUD_API_URL` to point it at a deployed API.

---

## 2. Public demo

Three public addresses, all on free plans that sign in with GitHub:

| What | Where |
|---|---|
| API, its documentation (`/docs`) and its database | Render |
| Dashboard | Vercel |
| Payments app | Vercel |

```
visitor's browser ──► dashboard on Vercel (static files) ──┐
        │                                                  ├──► API on Render (Docker) ──► PostgreSQL on Render
        └──────────► payments app on Vercel (static files) ┘
```

The public version runs in demo mode with the light settings: no broker, so the live feed opens the demo replay. Visitors cannot switch the model, put a policy change in force or change API keys, and everything they do is cleared once a day.

The two sites call the API directly, so the API has to know their addresses (CORS) and they have to know the API's address. That is why the sections below go back and forth once. It takes about 30 minutes, most of it waiting for the first build.

### 1. Push the code to GitHub

Render and Vercel build from the GitHub repository, so the branch you deploy must be pushed first.

```bash
git push origin main
```

### 2. Create the API and its database on Render

1. Go to https://dashboard.render.com and sign in with GitHub. When Render asks for access to your repositories, allow it for `Cost-Aware-Fraud-Detection-with-Delay-Aware-Decisioning`.
2. Click **New**, then **Blueprint**.
3. Choose the repository and the branch `main`. Render reads `render.yaml` and lists two things to create: the web service `fraud-api` and the database `fraud-db`.
4. Render asks for one value, `FRAUD_CORS_ORIGINS`. For now type `http://localhost:5173`. You change it in section 5.
5. Give the Blueprint any name, for example `fraud-demo`, and click **Apply**.
6. Wait until `fraud-api` says **Live**. The first build takes about 10 minutes.
7. Open `fraud-api` and copy its address at the top of the page, for example `https://fraud-api-xxxx.onrender.com`.
8. Check it: open `https://fraud-api-xxxx.onrender.com/ops/status`. It should show `"status": "ok"`, `"backend": "postgresql"` and model `v3`. The API documentation is at `https://fraud-api-xxxx.onrender.com/docs`.

### 3. Put the dashboard on Vercel

1. Go to https://vercel.com and sign in with GitHub (the free Hobby plan).
2. Click **Add New**, then **Project**, and import the repository. If it is not listed, click **Adjust GitHub App Permissions** and allow it.
3. **Project Name**: `fraud-dashboard`. Its address becomes `https://fraud-dashboard.vercel.app`, or that name with a suffix if it is taken.
4. **Root Directory**: click **Edit** and choose `dashboard`. Vercel recognises Vite by itself, and `dashboard/vercel.json` sets the rest.
5. Open **Environment Variables** and add:

   | Name | Value |
   |---|---|
   | `VITE_API_URL` | the API address from section 2, for example `https://fraud-api-xxxx.onrender.com` |

6. Click **Deploy**. When it finishes, copy the address Vercel shows under **Domains**.

### 4. Put the payments app on Vercel

1. In Vercel click **Add New**, then **Project**, and import the same repository again.
2. **Project Name**: `fraud-payments-demo`.
3. **Root Directory**: choose `demo-app`. **Framework Preset**: leave it as **Other**. `demo-app/vercel.json` runs `node build.mjs`, which copies the app and writes its `config.js` with the API's address.
4. Under **Environment Variables** add:

   | Name | Value |
   |---|---|
   | `DEMO_API_URL` | the API address from section 2 |

5. Click **Deploy** and copy its address.

If you change `VITE_API_URL` or `DEMO_API_URL` later, redeploy that project (its **Deployments** tab, the newest one, **Redeploy**): both are read when the site is built.

### 5. Tell the API where the two sites are

1. On Render open `fraud-api`, then **Environment**.
2. Set `FRAUD_CORS_ORIGINS` to the two Vercel addresses, separated by a comma, with no slash at the end, for example:

   ```
   https://fraud-dashboard.vercel.app,https://fraud-payments-demo.vercel.app
   ```

3. Click **Save, rebuild, and deploy** (or **Save and deploy**). Render restarts the API.

### 6. Check it

1. Open the dashboard. If the API was asleep, it says "Starting the server, this can take up to a minute" first. Then the login page shows the demo accounts.
2. Sign in as `analyst`, open **Live feed** and press **Start**. Transactions should appear.
3. Open the payments app and send each ready-made payment: "Pay a friend" is approved, "Unusual transfer" asks for the code shown on screen, "Account takeover" is blocked.
4. Back in the dashboard, the held payment is in the **Review queue**.

Send me the three addresses and I will check every page and the payment flow against them.

---

## Things to know about the free plans

Checked against Render's documentation in December 2026. If something behaves differently, check Render's and Vercel's pricing pages.

- **The API goes to sleep** after 15 minutes without visitors. The next visitor wakes it. Render says this takes about a minute for a typical app. This API loads its machine learning libraries and the model as it starts, which takes longer: with the free plan's 0.1 CPU imitated in Docker, it answered after 104 to 147 seconds. Until then the dashboard and the payments app say the server is starting, and they keep trying for up to 5 minutes. Before a presentation, open the dashboard a few minutes early.
- **Memory is limited to 512 MB.** In the same check the API's memory peaked at 217 MB, while scoring, explaining, replaying and running the demo payments.
- **The free PostgreSQL database expires 30 days after it is created.** Render then gives 14 days to upgrade it to a paid plan, and after that deletes it. Only one free database can exist per Render workspace. Two ways to go on after 30 days:
  - Delete `fraud-db` on Render and apply the Blueprint again (**Blueprints**, `fraud-demo`, **Manual Sync**). Render creates a new free database, and the API fills it again on start.
  - Or run without PostgreSQL: on `fraud-api`, **Environment**, delete `FRAUD_DATABASE_URL`. The API then uses SQLite inside its container. The free plan has no lasting disk, so the database starts empty after every restart or wake-up, and the API fills it again each time. That made a start about 40 seconds longer in the Docker check, and visitors' work is cleared at every wake-up rather than once a day. The demo stays up for good.
- **There is no broker.** Render's free plan has no Kafka, so the streaming pipeline does not run there. The live feed then has nothing under **Company traffic** and opens **Demo replay**, where the API itself replays held-out transactions to the browser through the same scoring path.
- **Limits per visitor** (set in `render.yaml`, see Settings): 300 requests a minute, 60 of them scoring requests, 20 login attempts; the replay at most 20 transactions a second and 2 replays at once; batch files up to 1,000 rows. On 0.1 CPU the CPU is the real limit: with two replays running, each got about 1.2 transactions a second.
- **Free instance hours**: 750 a month per Render workspace, enough for one service that is always awake.

---

## Settings

The API reads its settings from environment variables. The most important ones:

| Variable | What it does | Demo value |
|---|---|---|
| `FRAUD_ENVIRONMENT` | `production` makes the API refuse to start with unsafe settings | `production` |
| `FRAUD_DEMO_MODE` | Shows the demo accounts on the login page. Turns off what would change the system for every visitor: switching the model, putting a policy change in force or restoring an old one, and creating, rotating or revoking API keys. Threshold and policy proposals can still be made | `true` |
| `FRAUD_DEMO_RESET_HOURS` | In demo mode, how often visitors' work (cases, decisions, replayed transactions, labels, audit log) is cleared. `0` turns the reset off | `24` (default) |
| `FRAUD_JWT_SECRET` | Signs the login tokens. Must be random and at least 32 characters in production | created by Render |
| `FRAUD_DATABASE_URL` | Database address. `postgres://` addresses from hosting platforms are accepted as they are | from Render |
| `FRAUD_CORS_ORIGINS` | Which websites may call the API (comma-separated) | the two Vercel addresses |
| `FRAUD_ADMIN_PASSWORD`, `FRAUD_ANALYST_PASSWORD` | Passwords for the two accounts. In production they must be changed unless demo mode is on | demo defaults |
| `FRAUD_RATE_LIMIT_PER_MINUTE` | Requests per minute per visitor (0 turns it off) | `300` |
| `FRAUD_LOGIN_ATTEMPTS_PER_MINUTE` | Login attempts per minute per visitor | `20` (default) |
| `FRAUD_SCORING_REQUESTS_PER_MINUTE` | Requests that run the model (scoring, explanations, batch files, policy previews, payment decisions) per minute per visitor. `0` turns it off | `60` (default `0`) |
| `FRAUD_REPLAY_MAX_SPEED` | The fastest the live feed's demo replay runs, in transactions per second | `20` (default `200`) |
| `FRAUD_REPLAY_MAX_STREAMS` | How many demo replays one worker runs at once. Another visitor is asked to try again in a minute. `0` means no cap | `2` (default `0`) |
| `FRAUD_BATCH_MAX_ROWS` | Most rows in one batch file | `1000` (default `10000`) |
| `WEB_CONCURRENCY` | Number of API worker processes | `1` on the free plan |
| `FRAUD_KAFKA_BOOTSTRAP_SERVERS` | Broker address for the streaming workers | not used |
| `FRAUD_STREAM_BATCH_SIZE`, `FRAUD_TOPIC_PARTITIONS` | Most messages a worker handles in one database transaction (200); partitions per topic (3) | not used |
| `PORT` | Port to listen on. Hosting platforms set it themselves | set by Render |

The dashboard has one setting, `VITE_API_URL`, used when it is built. Leave it empty locally; the development server forwards `/api` to the API.

The payments app has one too, `DEMO_API_URL`, read by `demo-app/build.mjs` when it is built for hosting. Locally it needs no build: `demo-app/config.js` points at `http://localhost:8000`.

---

## Security basics in place

- In production the API **will not start** with the development token secret, with the demo passwords (unless demo mode is on), or with `*` as the allowed website.
- **Passwords** are stored as salted PBKDF2 hashes (200,000 rounds). Login tokens expire after 8 hours.
- **Rate limits**: a general limit per visitor, a smaller one for the requests that run the model, and a much smaller one for login attempts against password guessing. Each worker process counts separately. The demo replay has its own speed limit and a cap on replays running at once.
- **Request size**: bodies over 1 MB are refused.
- **Security headers** on every response (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, and `Strict-Transport-Security` in production).
- **Roles**: analysts and admins see and can do different things. Every decision is written to the audit log.
- `/ops/status` shows the model version, database health and monitoring status, but never addresses, secrets or transactions. In demo mode it also lists the demo accounts, which are public anyway, and when the demo data is next reset.
- **Demo mode** (`fraud/service/demo.py`): switching the model, putting a policy change in force, restoring an old policy and changing API keys are refused; threshold and policy proposals change nothing until approved. Once a day visitors' work is cleared and the recipient history is seeded again. The demo cannot delete data: no endpoint deletes anything, and revoking API keys is refused. Users, model versions and drift reports are kept. On PostgreSQL a database lock makes sure only one worker does the reset.

## Several workers

With `WEB_CONCURRENCY` above 1 there are several API processes. Three things make that safe:

1. The one-time setup runs once, before the workers start (`python -m fraud.service.setup`), so they do not all create the same users and history rows at the same moment. With one worker, as on Render's free plan, the API does the setup itself as it starts (`scripts/start_api.sh`).
2. Each worker keeps its own copy of the model. After a rollback, the new active version is recorded in the database and every worker switches to it within 10 seconds.
3. Several workers need PostgreSQL. SQLite only allows one writer at a time, so with SQLite keep one worker.

## What has and has not been checked

- The automated tests (`pytest`) cover the status endpoint, demo mode (including the refused policy and API key changes), the production settings check, the security headers, the size limit, the login and scoring limits, the replay caps, running the setup twice, and workers following a rollback.
- The container was run with the free plan's limits imitated in Docker (`--cpus 0.1 --memory 512m`), with the settings in `render.yaml`, against PostgreSQL 16:
  - With the database already prepared, the API answered 104 to 147 seconds after it started. Before two changes made for this it took 197 seconds, and 237 seconds on an empty database. The changes: the API computes explanations with LightGBM's own TreeSHAP instead of importing `shap` (the values are identical: difference 0 on 500 replay rows), and with one worker the setup runs inside the API instead of in a second Python process. A first start on an empty database was not timed again after the changes.
  - Memory peaked at 217 MB of 512 MB.
  - Sign-in, the overview, the simulator, the Model lab, the API documentation and the five demo payments worked: two approved, one step-up passed with its code, two blocked. Approving a policy and creating an API key were refused. The replay ran at 20 per second when 60 was asked for, a third replay was told to try again, and 60 of 70 scoring requests in a row were answered and 10 refused.
  - The dashboard and the payments app, built as they are for Vercel and opened while the API restarted, showed "Starting the server, this can take up to a minute" until it answered, then the login page and a payment with its code check, with no browser errors.
- The container's start sequence was run on this laptop without Docker, on an empty SQLite database, with the production settings Render uses (`FRAUD_ENVIRONMENT=production`, demo mode, a random token secret, a CORS address). The migrations ran, the setup prepared the database, and the API served model v3: the status endpoint, sign-in, scoring, the Model lab and Explainability data all worked, with the production security headers. The API process stayed well under Render's 512 MB, and PyTorch was not loaded.
- The API has been run on PostgreSQL 17 with 1, 2 and 4 workers, started the same way as the container (setup once, then the workers), by `scripts/benchmark_api.py`. Every request in those runs succeeded. The timings are in the README.
- `docker compose up` has been run on this laptop, with and without the light settings: the API applied the migrations to an existing database, the workers created the topics, and decisions reached PostgreSQL and the live feed. The whole test suite also passes on PostgreSQL 16 (`FRAUD_TEST_DATABASE_URL`).
- Docker keeps its images in one disk file that only grows. On this laptop it filled drive C:, which stopped Docker; its disk image now lives on D: (Docker Desktop → Settings → Resources → Advanced → Disk image location).
- The CI workflow (`.github/workflows/ci.yml`) builds and starts the full `docker compose` stack, checks that streamed decisions reach PostgreSQL, and runs the test that kills a scoring worker against Redpanda.
- The public deployment above has not been done yet. It needs your Render and Vercel accounts. Render's real 0.1 CPU may be faster or slower than the Docker imitation, so the wake-up time is only known once it runs there.
