"""
Application settings via pydantic-settings.

All configuration is driven by environment variables with sensible defaults.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Centralised application configuration."""

    # Service
    service_name: str = "ee-multi-agent-system"
    service_version: str = "1.0.0"
    debug: bool = False

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Database (PostgreSQL)
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/governance",
        description="Async SQLAlchemy connection string",
    )

    # Policy config path
    policy_config_path: str = "app/config/policies.yaml"

    model_config = {"env_file": ".env", "env_prefix": "MAS_"}


settings = Settings()
