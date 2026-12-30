#!/bin/sh
# Starts the API in its container (see the Dockerfile).
#
# 1. Apply the database migrations.
# 2. Prepare the database: users, model versions, demo history. With several
#    workers this runs once here, before they start, so they do not all do it
#    at the same moment. With one worker the app does it itself as it starts,
#    which saves loading Python's libraries a second time (most of a minute on
#    a free hosting plan).
# 3. Start the workers. --proxy-headers makes the rate limiter see the
#    visitor's address rather than the hosting platform's proxy.
set -e

alembic upgrade head

if [ "${WEB_CONCURRENCY:-1}" -gt 1 ]; then
    python -m fraud.service.setup
    export FRAUD_SETUP_ON_START=false
else
    export FRAUD_SETUP_ON_START=true
fi

exec uvicorn fraud.service.app:app --host 0.0.0.0 --port "${PORT:-8000}" \
    --workers "${WEB_CONCURRENCY:-1}" --proxy-headers --forwarded-allow-ips='*'
