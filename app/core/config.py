from functools import lru_cache
from typing import Literal

from pydantic import PostgresDsn, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration validated by Pydantic.
    Loaded centrally from .env file or environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    PROJECT_NAME: str = "Deep Query (DQ) API"
    API_V1_STR: str = "/api/v1"

    SECRET_KEY: str
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 11520 # 8 days by default
    CORS_ORIGINS: list[str] = []

    # PostgreSQL configuration
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_SERVER: str
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str

    LOG_LEVEL: str = "INFO"

    # Azure OpenAI Configuration Stub (for later phases)
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_VERSION: str
    AZURE_DEPLOYMENT_NAME: str

    # Phase 2 — per-role model deployment names
    AZURE_DEPLOYMENT_PLANNER: str
    AZURE_DEPLOYMENT_WEBPAGE_ANALYSIS: str
    AZURE_DEPLOYMENT_CONTEXT_BUILDER: str
    AZURE_DEPLOYMENT_REASONING: str
    AZURE_DEPLOYMENT_SYNTHESIS: str
    AZURE_DEPLOYMENT_EMBEDDING: str

    # Phase 2 — SearchXNG
    SEARCHXNG_BASE_URL: str
    SEARCHXNG_TIMEOUT_SECONDS: int = 15
    SEARCHXNG_MAX_RESULTS: int = 10

    # Phase 3 — PDF Export
    PDF_EXPORT_DIR: str = "./exports"

    @computed_field
    def SQLALCHEMY_DATABASE_URI(self) -> PostgresDsn:
        """Constructs the async valid SQLAlchemy URI."""
        return PostgresDsn.build(
            scheme="postgresql+asyncpg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_SERVER,
            port=self.POSTGRES_PORT,
            path=f"{self.POSTGRES_DB}",
        )


@lru_cache
def get_settings() -> Settings:
    """Returns a cached instance of settings to avoid re-parsing."""
    return Settings()
