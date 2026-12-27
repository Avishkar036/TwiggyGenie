"""Application settings loaded from environment variables and an optional .env file."""

import hmac
import ipaddress
import re
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API application."""

    app_name: str = "Twiggy Genie Commerce API"
    # Fail closed for developer-only routes if deployment forgets this setting.
    environment: str = "production"
    demo_auth_enabled: bool = False
    demo_auth_access_code_sha256: str | None = None
    demo_auth_max_failures: int = 60
    demo_auth_window_seconds: int = 300
    demo_auth_token_expire_seconds: int = 900
    demo_auth_default_city: str = "Pune"
    database_url: str | None = None
    jwt_secret_key: SecretStr
    jwt_access_token_expire_seconds: int = 1800
    jwt_issuer: str = "twiggy-genie-api"
    jwt_audience: str = "twiggy-genie-client"
    execution_grant_private_key: SecretStr | None = None
    execution_grant_active_kid: str | None = None
    execution_grant_public_keys: dict[str, str] = Field(default_factory=dict)
    execution_grant_retired_at: dict[str, int] = Field(default_factory=dict)
    execution_grant_lifetime_seconds: int = 120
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

    @field_validator("execution_grant_private_key")
    @classmethod
    def validate_execution_grant_private_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        if not value.get_secret_value().strip():
            raise ValueError("EXECUTION_GRANT_PRIVATE_KEY must not be empty")
        return value

    @field_validator("execution_grant_active_kid")
    @classmethod
    def validate_execution_grant_active_kid(cls, value: str | None) -> str | None:
        if value is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value) is None:
            raise ValueError("EXECUTION_GRANT_ACTIVE_KID is malformed")
        return value

    @field_validator("execution_grant_public_keys", mode="before")
    @classmethod
    def validate_execution_grant_public_keys(cls, value: object) -> dict[str, str]:
        if not isinstance(value, dict):
            raise ValueError("EXECUTION_GRANT_PUBLIC_KEYS must be a key-to-PEM mapping")
        for kid, pem in value.items():
            if (
                not isinstance(kid, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", kid) is None
                or not isinstance(pem, str)
                or not pem.strip()
                or "PRIVATE KEY" in pem
            ):
                raise ValueError("EXECUTION_GRANT_PUBLIC_KEYS contains malformed key data")
        return value

    @field_validator("execution_grant_retired_at", mode="before")
    @classmethod
    def validate_execution_grant_retired_at(cls, value: object) -> dict[str, int]:
        if not isinstance(value, dict) or any(
            not isinstance(kid, str) or type(retired_at) is not int
            for kid, retired_at in value.items()
        ):
            raise ValueError("EXECUTION_GRANT_RETIRED_AT must map key IDs to integer UTC epoch seconds")
        return value

    @field_validator("execution_grant_lifetime_seconds")
    @classmethod
    def validate_execution_grant_lifetime(cls, value: int) -> int:
        if not 30 <= value <= 300:
            raise ValueError("Execution-grant lifetime must be between 30 and 300 seconds")
        return value

    @field_validator("jwt_access_token_expire_seconds")
    @classmethod
    def validate_token_lifetime(cls, value: int) -> int:
        if not 60 <= value <= 86_400:
            raise ValueError("JWT access token lifetime must be between 60 and 86400 seconds")
        return value

    @field_validator("demo_auth_access_code_sha256")
    @classmethod
    def validate_demo_auth_verifier(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            return None
        if value is not None and re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
            raise ValueError("DEMO_AUTH_ACCESS_CODE_SHA256 must be a SHA-256 hex digest")
        return value.lower() if value is not None else None

    @field_validator("demo_auth_max_failures")
    @classmethod
    def validate_demo_auth_max_failures(cls, value: int) -> int:
        if not 1 <= value <= 100:
            raise ValueError("DEMO_AUTH_MAX_FAILURES must be between 1 and 100")
        return value

    @field_validator("demo_auth_window_seconds")
    @classmethod
    def validate_demo_auth_window(cls, value: int) -> int:
        if not 60 <= value <= 86_400:
            raise ValueError("DEMO_AUTH_WINDOW_SECONDS must be between 60 and 86400")
        return value

    @field_validator("demo_auth_token_expire_seconds")
    @classmethod
    def validate_demo_auth_token_lifetime(cls, value: int) -> int:
        if not 60 <= value <= 3_600:
            raise ValueError("DEMO_AUTH_TOKEN_EXPIRE_SECONDS must be between 60 and 3600")
        return value

    @field_validator("demo_auth_default_city")
    @classmethod
    def validate_demo_auth_city(cls, value: str) -> str:
        if not value.strip() or len(value) > 80:
            raise ValueError("DEMO_AUTH_DEFAULT_CITY must be a nonempty city name")
        return value.strip()

    @model_validator(mode="after")
    def validate_execution_grant_registry(self) -> Settings:
        if self.demo_auth_enabled and self.demo_auth_access_code_sha256 is None:
            raise ValueError("Enabled demo authentication requires DEMO_AUTH_ACCESS_CODE_SHA256")
        if self.demo_auth_enabled and self.demo_auth_default_city.casefold() not in {
            city.casefold() for city in self.supported_cities
        }:
            raise ValueError("DEMO_AUTH_DEFAULT_CITY must be included in SUPPORTED_CITIES")
        private_key = self.execution_grant_private_key
        active_kid = self.execution_grant_active_kid
        public_keys = self.execution_grant_public_keys
        retired_at = self.execution_grant_retired_at
        if private_key is None and active_kid is None and not public_keys and not retired_at:
            return self
        if active_kid is None or active_kid not in public_keys or not public_keys:
            raise ValueError("Execution-grant configuration requires an active kid in the public-key registry")
        retired_kids = set(public_keys) - {active_kid}
        if set(retired_at) != retired_kids:
            raise ValueError("Every non-active execution-grant key requires bounded retirement metadata")
        if any(type(value) is not int or value <= 0 for value in retired_at.values()):
            raise ValueError("Execution-grant retirement timestamps must be positive UTC epoch seconds")
        if any(value > int(time.time()) for value in retired_at.values()):
            raise ValueError("Execution-grant retirement timestamps cannot be in the future")
        if private_key is not None and hmac.compare_digest(
            private_key.get_secret_value().encode("utf-8"),
            self.jwt_secret_key.get_secret_value().encode("utf-8"),
        ):
            raise ValueError("Execution-grant private key must be separate from JWT_SECRET_KEY")
        return self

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
