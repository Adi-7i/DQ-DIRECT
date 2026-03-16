import re
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import Literal

from pydantic import Field, PostgresDsn, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEPLOYMENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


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
    DATABASE_URL: str | None = None
    POSTGRES_USER: str | None = None
    POSTGRES_PASSWORD: str | None = None
    POSTGRES_SERVER: str | None = None
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str | None = None

    LOG_LEVEL: str = "INFO"

    # Provider A — Cynerza Unified Endpoint (OpenAI SDK-compatible)
    CYNERZA_API_KEY: str
    CYNERZA_BASE_URL: str = "https://cynerza-2026.services.ai.azure.com/openai/v1/"

    # Provider B — Azure GPT-4.1 (isolated resource)
    GPT4_API_KEY: str
    GPT4_BASE_URL: str = "https://revmaxx-prod-resource.cognitiveservices.azure.com"
    GPT4_API_VERSION: str = "2024-12-01-preview"
    GPT4_DEPLOYMENT: str = "gpt-4.1"

    # Centralized role → deployment mapping (single source of truth)
    DEPLOYMENT_MAP: Mapping[str, str] = Field(
        default_factory=lambda: {
            "planner": "GPT-OSS-120B",
            "webpage_analysis": "DeepSeek-V3.1",
            "context_builder": "DeepSeek-V3.1",
            "reasoning": "DeepSeek-R1-0528",
            "embedding": "text-embedding-3-small",
            "synthesis": "gpt-4.1",
            "diagram": "FLUX-1.1-pro",
        }
    )

    # Centralized deployment → provider mapping (routing truth)
    PROVIDER_MAP: Mapping[str, str] = Field(
        default_factory=lambda: {
            "GPT-OSS-120B": "cynerza",
            "DeepSeek-V3.1": "cynerza",
            "DeepSeek-R1-0528": "cynerza",
            "text-embedding-3-small": "cynerza",
            "FLUX-1.1-pro": "cynerza",
            "gpt-4.1": "azure_gpt4",
        }
    )

    # Phase 2 — SearchXNG
    SEARCHXNG_BASE_URL: str
    SEARCHXNG_TIMEOUT_SECONDS: int = 15
    SEARCHXNG_MAX_RESULTS: int = 10

    # Phase 3 — PDF Export
    PDF_EXPORT_DIR: str = "./exports"
    DOCUMENT_UPLOAD_DIR: str = "./uploads/documents"
    DOCUMENT_MAX_FILE_SIZE_BYTES: int = 25 * 1024 * 1024

    @field_validator("CYNERZA_BASE_URL", "GPT4_BASE_URL", mode="before")
    @classmethod
    def _normalize_base_urls(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("Base URL must be a string")
        normalized = value.rstrip("/")
        if not normalized:
            raise ValueError("Base URL must not be empty")
        return normalized

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("DATABASE_URL must be a string")

        normalized = value.strip()
        if not normalized:
            return None
        if normalized.startswith("postgres://"):
            normalized = "postgresql://" + normalized[len("postgres://") :]
        if normalized.startswith("postgresql://"):
            normalized = "postgresql+asyncpg://" + normalized[len("postgresql://") :]
        return normalized

    @staticmethod
    def _validate_deployment_name(name: str) -> None:
        if not name:
            raise ValueError("Deployment names must not be empty")
        if any(ch.isspace() for ch in name):
            raise ValueError(f"Deployment names must not contain whitespace: {name!r}")
        if not _DEPLOYMENT_NAME_PATTERN.fullmatch(name):
            raise ValueError(f"Invalid deployment name format: {name!r}")

    @model_validator(mode="after")
    def _validate_and_freeze_maps(self) -> "Settings":
        deployment_map = dict(self.DEPLOYMENT_MAP)
        provider_map = dict(self.PROVIDER_MAP)

        for deployment in deployment_map.values():
            self._validate_deployment_name(deployment)

        for deployment in provider_map:
            self._validate_deployment_name(deployment)

        missing_providers = sorted(
            deployment
            for deployment in set(deployment_map.values())
            if deployment not in provider_map
        )
        if missing_providers:
            raise ValueError(
                f"Missing provider mapping for deployment: {missing_providers[0]}"
            )

        self.DEPLOYMENT_MAP = MappingProxyType(deployment_map)
        self.PROVIDER_MAP = MappingProxyType(provider_map)
        return self

    @model_validator(mode="after")
    def _validate_database_config(self) -> "Settings":
        if self.DATABASE_URL:
            return self

        required_db_fields = {
            "POSTGRES_USER": self.POSTGRES_USER,
            "POSTGRES_PASSWORD": self.POSTGRES_PASSWORD,
            "POSTGRES_SERVER": self.POSTGRES_SERVER,
            "POSTGRES_DB": self.POSTGRES_DB,
        }
        missing = [name for name, value in required_db_fields.items() if not value]
        if missing:
            raise ValueError(
                "Set DATABASE_URL or provide all POSTGRES_* settings. "
                f"Missing: {', '.join(missing)}"
            )
        return self

    @computed_field
    def SQLALCHEMY_DATABASE_URI(self) -> str:
        """Constructs the async valid SQLAlchemy URI."""
        if self.DATABASE_URL:
            return self.DATABASE_URL

        return str(PostgresDsn.build(
            scheme="postgresql+asyncpg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_SERVER,
            port=self.POSTGRES_PORT,
            path=f"{self.POSTGRES_DB}",
        ))


@lru_cache
def get_settings() -> Settings:
    """Returns a cached instance of settings to avoid re-parsing."""
    return Settings()
