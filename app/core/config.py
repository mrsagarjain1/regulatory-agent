"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file.

    Required variables will cause startup failure with a clear error
    if not provided (pydantic-settings raises ValidationError automatically).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # MongoDB
    MONGODB_URI: str
    MONGODB_DB_NAME: str = "irdai_regulations"

    # LLM / DeepSeek
    DEEPSEEK_API_KEY: str
    LLM_BASE_URL: str = "https://api.deepseek.com"
    LLM_MODEL: str = "deepseek-chat"

    # Scraper
    SCRAPE_CONFIG_PATH: str = "scrape_config.json"
    SCRAPE_INTERVAL_HOURS: int = 24

    # Keep-alive (prevents Render free tier from sleeping)
    # Render injects RENDER_EXTERNAL_URL automatically on deploy.
    KEEP_ALIVE_ENABLED: bool = True
    KEEP_ALIVE_INTERVAL_MINUTES: int = 14
    RENDER_EXTERNAL_URL: str = "https://irdai-regulation-agent.onrender.com"

    # Chunking
    CHUNK_MAX_TOKENS: int = 500
    CHUNK_OVERLAP_TOKENS: int = 100

    # Retrieval
    SIMILARITY_THRESHOLD: float = 0.7
    TOP_K: int = 10

    # LLM Parameters
    LLM_TEMPERATURE: float = 0.3

    # Application
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    APP_ENV: str = "development"
    APP_LOG_LEVEL: str = "INFO"


def get_settings() -> Settings:
    """Load and validate settings. Raises ValidationError if required vars are missing."""
    return Settings()
