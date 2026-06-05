"""Configuration module using Pydantic Settings."""

import logging
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings from environment variables."""

    # LangSmith Configuration
    langsmith_api_key: str
    langsmith_project_name: str
    langsmith_base_url: str = "https://api.smith.langchain.com"

    # Groq Configuration
    groq_api_key: str
    # Optional OpenRouter fallback key (OPENROUTER_API_KEY in .env)
    openrouter_api_key: str | None = None

    # MongoDB Configuration
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "ai_observability"

    # Batch Job Configuration
    batch_interval_hours: int = 24
    thread_gap_minutes: int = 30

    # Classification Configuration
    node_classification_confidence_threshold: float = 0.75
    trace_classification_confidence_threshold: float = 0.70

    # Logging Configuration
    log_level: str = "INFO"

    class Config:
        """Pydantic settings config."""
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance (singleton pattern)."""
    return Settings()


# Module-level singleton
settings = get_settings()

# Configure logging
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
