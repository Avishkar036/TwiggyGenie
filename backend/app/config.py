"""Application settings loaded from environment variables and an optional .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API application."""

    app_name: str = "Twiggy Genie Commerce API"
    environment: str = "development"
    database_url: str | None = None
    jwt_secret_key: SecretStr
    jwt_access_token_expire_seconds: int = 1800
    jwt_issuer: str = "twiggy-genie-api"
    jwt_audience: str = "twiggy-genie-client"

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret_key(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value()
        normalized = "".join(character for character in secret.lower() if character.isalnum())
        placeholders = (
            "changeme", "replacewith", "placeholder", "example", "yoursecret",
            "insecure", "password", "secretkey",
        )
        if any(marker in normalized for marker in placeholders):
            raise ValueError("JWT_SECRET_KEY must not be a placeholder")
        if len(secret.encode("utf-8")) < 32:
            raise ValueError("JWT_SECRET_KEY must contain at least 32 bytes")
        if len(set(secret)) < 8:
            raise ValueError("JWT_SECRET_KEY must contain sufficient variation")
        return value

    @field_validator("jwt_access_token_expire_seconds")
    @classmethod
    def validate_token_lifetime(cls, value: int) -> int:
        if not 60 <= value <= 86_400:
            raise ValueError("JWT access token lifetime must be between 60 and 86400 seconds")
        return value

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
