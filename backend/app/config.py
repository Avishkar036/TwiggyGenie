"""Application settings loaded from environment variables and an optional .env file."""

import ipaddress
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import SecretStr, ValidationError, field_validator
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
    mcp_server_url: str | None = None
    supported_cities: tuple[str, ...] = ("Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune")

    @field_validator("supported_cities", mode="before")
    @classmethod
    def validate_supported_cities(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("SUPPORTED_CITIES must be a nonempty list of city names")
        if any(not isinstance(city, str) or not city.strip() for city in value):
            raise ValueError("SUPPORTED_CITIES entries must be nonempty strings")
        cities = tuple(city.strip() for city in value)
        normalized = [city.casefold() for city in cities]
        if len(normalized) != len(set(normalized)):
            raise ValueError("SUPPORTED_CITIES entries must be unique")
        return cities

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


def _validated_cors_origins(value: object) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError("CORS_ALLOWED_ORIGINS must be a list of explicit origins")
    origins: list[str] = []
    for candidate in value:
        if not isinstance(candidate, str) or not candidate or candidate != candidate.strip() or candidate == "*":
            raise ValueError("CORS_ALLOWED_ORIGINS contains an invalid origin")
        try:
            parsed = urlsplit(candidate)
            hostname = parsed.hostname
            port = parsed.port
        except ValueError as exc:
            raise ValueError("CORS_ALLOWED_ORIGINS contains an invalid origin") from exc
        if (parsed.scheme.lower() not in {"http", "https"} or not hostname or
                parsed.username is not None or parsed.password is not None or
                parsed.path not in {"", "/"} or parsed.query or parsed.fragment or
                parsed.netloc.endswith(":") or "?" in candidate or "#" in candidate):
            raise ValueError("CORS_ALLOWED_ORIGINS must contain origins without credentials, paths, query, or fragment")
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("CORS_ALLOWED_ORIGINS contains an invalid port")
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            labels = hostname.split(".")
            if not labels or any(not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) for label in labels):
                raise ValueError("CORS_ALLOWED_ORIGINS contains an invalid hostname")
        normalized_host = f"[{hostname.lower()}]" if ":" in hostname else hostname.lower()
        scheme = parsed.scheme.lower()
        normalized = f"{scheme}://{normalized_host}"
        if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
            normalized += f":{port}"
        origins.append(normalized)
    if len(origins) != len(set(origins)):
        raise ValueError("CORS_ALLOWED_ORIGINS entries must be unique")
    return tuple(origins)


class CorsSettings(BaseSettings):
    """Explicit browser origins; an empty list disables cross-origin access."""

    cors_allowed_origins: tuple[str, ...] = ()

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def validate_cors_allowed_origins(cls, value: object) -> tuple[str, ...]:
        return _validated_cors_origins(value)

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_cors_settings() -> CorsSettings:
    return CorsSettings()


class DatabaseSettings(BaseSettings):
    """Database-only settings used by migration commands without JWT coupling."""

    database_url: str

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_database_url(*, env_file: Path | None = None) -> str:
    """Resolve DATABASE_URL with the same environment and backend/.env precedence as the API."""
    try:
        settings = DatabaseSettings(_env_file=env_file) if env_file is not None else DatabaseSettings()
    except ValidationError as exc:
        raise RuntimeError(
            "DATABASE_URL is required for Alembic; set it in the environment or backend/.env"
        ) from exc
    return settings.database_url


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
