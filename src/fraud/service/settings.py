"""Service configuration, from environment variables (prefix ``FRAUD_``) or ``.env``."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from fraud.config import PROJECT_ROOT

DEV_SECRET = "dev-only-secret-change-me"
DEMO_ADMIN_PASSWORD = "admin123"
DEMO_ANALYST_PASSWORD = "analyst123"
DEMO_APPROVER_PASSWORD = "approver123"
# The demo payments app's key. Public on purpose: it is only accepted in
# development and in the public demo (see api_keys.ensure_demo_client).
DEMO_API_KEY = "fdk_demo_payments-app-local-key"


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", env_file=PROJECT_ROOT / ".env", extra="ignore")

    # "development" or "production". In production the service refuses to
    # start with unsafe settings (see settings_problems below).
    environment: str = "development"

    # Public demo: the login page shows the demo accounts, admin actions that
    # would change the system for every visitor (model, policy, API keys) are off, and
    # visitors' work is cleared every demo_reset_hours (0 turns the reset off).
    # See fraud/service/demo.py.
    demo_mode: bool = False
    demo_reset_hours: float = 24

    # With several workers the database is prepared once, before they start
    # (python -m fraud.service.setup), so each worker must skip it.
    setup_on_start: bool = True

    # PostgreSQL in docker-compose; a local SQLite file otherwise.
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'api' / 'fraud.db').as_posix()}"

    model_name: str = "fraud_scorer"
    model_version: str | None = None

    jwt_secret: str = DEV_SECRET
    jwt_algorithm: str = "HS256"
    token_minutes: int = 480

    # Demo accounts created on first start if the users table is empty.
    admin_username: str = "admin"
    admin_password: str = DEMO_ADMIN_PASSWORD
    analyst_username: str = "analyst"
    analyst_password: str = DEMO_ANALYST_PASSWORD
    # A second admin, so a policy change can be proposed by one admin and approved by another.
    approver_username: str = "approver"
    approver_password: str = DEMO_APPROVER_PASSWORD

    cors_origins: str = ("http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174,"
                         "http://localhost:8501")
    rate_limit_per_minute: int = 1200          # per client address and worker; 0 disables
    login_attempts_per_minute: int = 20        # per client address and worker; 0 disables
    # The requests that run the model (scoring, explanations, batch files,
    # policy previews, payment decisions), per client address and worker; 0 disables.
    scoring_requests_per_minute: int = 0
    max_request_bytes: int = 1_000_000         # larger request bodies are refused (413)

    # Decisions API (/v1)
    demo_api_key: str = DEMO_API_KEY
    client_rate_limit_per_minute: int = 600   # default for new API clients; 0 disables
    otp_ttl_seconds: int = 300                # how long a step-up code stays valid
    otp_max_attempts: int = 3
    # Put the simulated one-time code in the decision response, so the demo can
    # show it as a text message. Default: on in development and in the public demo.
    otp_reveal_code: bool | None = None
    batch_max_rows: int = 10_000
    batch_max_bytes: int = 5_000_000

    # Streaming pipeline (fraud.streaming): Kafka-compatible broker and topics.
    kafka_bootstrap_servers: str = "localhost:9092"
    topic_partitions: int = 3
    transactions_topic: str = "transactions"
    decisions_topic: str = "decisions"
    transactions_dead_letter_topic: str = "transactions.dead-letter"
    decisions_dead_letter_topic: str = "decisions.dead-letter"
    scoring_consumer_group: str = "scoring-worker"
    sink_consumer_group: str = "sink-worker"
    stream_batch_size: int = 200               # messages a worker handles per database transaction
    stream_max_attempts: int = 3               # tries for one message before it goes to the dead-letter topic
    stream_poll_seconds: float = 0.2           # how long a worker waits for a message before checking for a stop

    label_maturity_days: float = 2
    max_label_age_days: float | None = None    # overrides the bundle's fallback limit when set

    # The live feed's demo replay (WS /ops/stream): the fastest a visitor may
    # replay, and how many replays one worker runs at once (0 = no cap).
    replay_max_speed: float = 200.0
    replay_max_streams: int = 0
    replay_path: str = str(PROJECT_ROOT / "api" / "data" / "replay.csv")
    replay_history_path: str = str(PROJECT_ROOT / "api" / "data" / "replay_history.csv")
    simulator_dir: str = str(PROJECT_ROOT / "results" / "simulator")

    @property
    def reveal_otp(self) -> bool:
        if self.otp_reveal_code is not None:
            return self.otp_reveal_code
        return self.demo_mode or self.environment == "development"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


def settings_problems(settings: ServiceSettings) -> list[str]:
    """Settings that are fine on a laptop but unsafe on a public server."""
    problems = []
    if settings.jwt_secret == DEV_SECRET or len(settings.jwt_secret) < 32:
        problems.append("FRAUD_JWT_SECRET must be set to a random value of at least 32 characters")
    demo_passwords = (settings.admin_password == DEMO_ADMIN_PASSWORD
                      or settings.analyst_password == DEMO_ANALYST_PASSWORD
                      or settings.approver_password == DEMO_APPROVER_PASSWORD)
    if demo_passwords and not settings.demo_mode:
        problems.append("the demo passwords are in use: set FRAUD_ADMIN_PASSWORD, FRAUD_ANALYST_PASSWORD and "
                        "FRAUD_APPROVER_PASSWORD, "
                        "or FRAUD_DEMO_MODE=true for a public demo")
    if settings.otp_reveal_code and settings.environment == "production" and not settings.demo_mode:
        problems.append("FRAUD_OTP_REVEAL_CODE puts the one-time codes in API responses: turn it off in production")
    if "*" in settings.cors_origin_list:
        problems.append("FRAUD_CORS_ORIGINS must list the dashboard's address, not '*'")
    return problems


def check_settings(settings: ServiceSettings) -> list[str]:
    """Stop a production start with unsafe settings; elsewhere just return the warnings."""
    problems = settings_problems(settings)
    if problems and settings.environment == "production":
        raise RuntimeError("Unsafe settings for production: " + "; ".join(problems))
    return problems


@lru_cache
def get_service_settings() -> ServiceSettings:
    return ServiceSettings()
