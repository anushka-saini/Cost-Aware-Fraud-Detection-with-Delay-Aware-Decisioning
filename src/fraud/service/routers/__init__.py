"""HTTP endpoints, one module per area.

- /v1: the decisions API for payment apps, with an API key (payment_decisions).
- /ops: everything behind the operations dashboard, mostly with a sign-in.
- /health: at the root, for load balancers and hosting platforms.
"""

from fraud.service.routers import (
    api_keys,
    audit_log,
    auth,
    batch,
    cases,
    health,
    ieee_cis_local,
    kpis,
    labels,
    model_versions,
    monitoring,
    overview,
    payment_decisions,
    policy,
    replay_feed,
    reports,
    results,
    scoring,
    simulator,
    status,
    streamed_decisions,
)

# Routers whose requests may use the model or demo data: before each request the
# worker follows the active model version, and the public demo is reset when due.
MODEL_ROUTERS = [
    health.router,
    status.router,
    auth.router,
    scoring.router,
    model_versions.router,
    cases.router,
    labels.router,
    monitoring.router,
    overview.router,
    simulator.router,
    audit_log.router,
    results.router,
    payment_decisions.router,
    batch.router,
    kpis.router,
    policy.router,
    api_keys.router,
]

# Read-only files and feeds that need neither.
OTHER_ROUTERS = [reports.router, replay_feed.router, streamed_decisions.router, ieee_cis_local.router]
