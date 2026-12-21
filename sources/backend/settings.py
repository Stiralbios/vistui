from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings


class AppSettings(BaseSettings):
    APP_ENVIRONMENT: Literal["DEV", "TEST", "PROD"] = "DEV"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    JWT_ALGORITHM: str = "HS256"
    JWT_SECRET_KEY: SecretStr = SecretStr("OSEF")
    JWT_ACCESS_TOKEN_EXPIRATION_MINUTES: int = 60
    VISTUI_DATABASE_URL: SecretStr = SecretStr("postgresql+psycopg_async://vistui:vistui@localhost:5433/vistui")
    ALLOWED_CORS_ORIGINS: list[str] = ["*"]
    VISTUI_SEED_DEMO: bool = False
    # Default protected window — the x most recent messages of a chat that are never
    # added to facts/events/topics until newer messages push them out of the window.
    # ChatGroups can override it per group via their config's protected_message_count.
    VISTUI_PROTECTED_MESSAGE_COUNT: int = 10
    VISTUI_BATCH_INTERVAL_SECONDS: int = 20
    # Batch worker: per-round work limits. Salience stages select on their NULL-column
    # queues; the consolidation stages (event/topic/fact) process messages one by one,
    # up to their limit per round. Embeddings are now computed synchronously on
    # create/update, so no standalone embedding stage remains. See
    # documentations/architecture/batch-consolidation.md.
    VISTUI_BATCH_SALIENCE_LIMIT: int = 5
    VISTUI_BATCH_MEMORY_SALIENCE_LIMIT: int = 15
    VISTUI_BATCH_EVENT_MESSAGE_LIMIT: int = 5
    VISTUI_BATCH_TOPIC_MESSAGE_LIMIT: int = 5
    VISTUI_BATCH_FACT_MESSAGE_LIMIT: int = 5
    # Memory regeneration: after a message deletion, each round rebuilds up to this
    # many stale events, topics and facts of each kind from the messages that remain.
    VISTUI_BATCH_REGENERATION_LIMIT: int = 5
    # Topic consolidation job: a topic becomes eligible when its linked-message count
    # AND its body line count both strictly exceed their thresholds; the job processes
    # up to VISTUI_TOPIC_CONSOLIDATION_LIMIT topics per round, one round every
    # VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS (independent of the main batch round).
    # See documentations/architecture/batch-consolidation.md.
    VISTUI_TOPIC_TRIM_LINK_THRESHOLD: int = 25
    VISTUI_TOPIC_TRIM_LINE_THRESHOLD: int = 20
    VISTUI_TOPIC_CONSOLIDATION_LIMIT: int = 5
    VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS: int = 60


class InitSettings(BaseSettings):
    DEFAULT_EMAIL: str | None = None
    DEFAULT_PASSWORD: SecretStr | None = None
