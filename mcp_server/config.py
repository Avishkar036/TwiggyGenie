"""Environment-based settings for the separate MCP server."""

from dataclasses import dataclass
import json
import os
from typing import Any
from urllib.parse import urlsplit


_LOCAL_ALLOWED_HOSTS = (
    "127.0.0.1:*",
    "localhost:*",
    "[::1]:*",
    "mcp.test:*",
    "testserver",
)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration with public grant keys but no signing/user secrets."""

    commerce_api_base_url: str
    host: str
    port: int
    execution_grant_active_kid: str | None
    execution_grant_public_keys: dict[str, str]
    execution_grant_retired_at: dict[str, int]
    execution_grant_lifetime_seconds: int
    allowed_hosts: tuple[str, ...]

    @staticmethod
    def _json_mapping(env_name: str) -> dict[str, Any]:
        raw = os.getenv(env_name)
        if raw is None or not raw:
            return {}
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{env_name} must be a JSON object") from None
        if not isinstance(value, dict):
            raise ValueError(f"{env_name} must be a JSON object")
        return value

    @staticmethod
    def _allowed_hosts_from_environment() -> tuple[str, ...]:
        """Return local defaults plus strictly validated, exact configured hosts."""
        raw = os.getenv("MCP_ALLOWED_HOSTS")
        if raw is None or not raw:
            return _LOCAL_ALLOWED_HOSTS
        try:
            configured = json.loads(raw)
        except (TypeError, ValueError):
            raise ValueError("MCP_ALLOWED_HOSTS must be a JSON array of hostnames") from None
        if not isinstance(configured, list) or not configured:
            raise ValueError("MCP_ALLOWED_HOSTS must be a non-empty JSON array of hostnames")

        validated: list[str] = list(_LOCAL_ALLOWED_HOSTS)
        for entry in configured:
            if not isinstance(entry, str) or not entry or entry != entry.strip():
                raise ValueError("MCP_ALLOWED_HOSTS contains an invalid hostname")
            # Configured deployment entries are exact DNS names, optionally with
            # an explicit numeric port. Wildcards and URL components are forbidden.
            try:
                parsed = urlsplit(f"//{entry}")
                hostname = parsed.hostname
                port = parsed.port
            except ValueError:
                raise ValueError("MCP_ALLOWED_HOSTS contains an invalid hostname") from None
            if (
                hostname is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or "*" in entry
                or any(char.isspace() for char in entry)
            ):
                raise ValueError("MCP_ALLOWED_HOSTS contains an invalid hostname")
            try:
                ascii_host = hostname.encode("idna").decode("ascii").lower()
            except UnicodeError:
                raise ValueError("MCP_ALLOWED_HOSTS contains an invalid hostname") from None
            labels = ascii_host.split(".")
            if any(
                not label
                or len(label) > 63
                or label[0] == "-"
                or label[-1] == "-"
                or any(not (char.isascii() and (char.isalnum() or char == "-")) for char in label)
                for label in labels
            ) or len(ascii_host) > 253:
                raise ValueError("MCP_ALLOWED_HOSTS contains an invalid hostname")
            canonical = ascii_host if port is None else f"{ascii_host}:{port}"
            if canonical not in validated:
                validated.append(canonical)
        return tuple(validated)

    @classmethod
    def from_environment(cls) -> "Settings":
        base_url = os.getenv("COMMERCE_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("COMMERCE_API_BASE_URL must be an absolute HTTP or HTTPS URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("COMMERCE_API_BASE_URL must not contain credentials, query, or fragment")

        port_value = os.getenv("MCP_SERVER_PORT", "8001")
        try:
            port = int(port_value)
        except ValueError as exc:
            raise ValueError("MCP_SERVER_PORT must be an integer") from exc
        if not 1 <= port <= 65535:
            raise ValueError("MCP_SERVER_PORT must be between 1 and 65535")

        lifetime_value = os.getenv("EXECUTION_GRANT_LIFETIME_SECONDS", "120")
        try:
            lifetime = int(lifetime_value)
        except ValueError:
            raise ValueError("EXECUTION_GRANT_LIFETIME_SECONDS must be an integer") from None
        if not 30 <= lifetime <= 300:
            raise ValueError("EXECUTION_GRANT_LIFETIME_SECONDS must be between 30 and 300")

        active_kid = os.getenv("EXECUTION_GRANT_ACTIVE_KID")
        public_keys = cls._json_mapping("EXECUTION_GRANT_PUBLIC_KEYS")
        retired_at = cls._json_mapping("EXECUTION_GRANT_RETIRED_AT")
        if any(not isinstance(kid, str) or not isinstance(pem, str) for kid, pem in public_keys.items()):
            raise ValueError("EXECUTION_GRANT_PUBLIC_KEYS contains invalid key data")
        if any(not isinstance(kid, str) or type(timestamp) is not int for kid, timestamp in retired_at.items()):
            raise ValueError("EXECUTION_GRANT_RETIRED_AT contains invalid timestamps")

        return cls(
            commerce_api_base_url=base_url,
            host=os.getenv("MCP_SERVER_HOST", "127.0.0.1"),
            port=port,
            execution_grant_active_kid=active_kid,
            execution_grant_public_keys=public_keys,
            execution_grant_retired_at=retired_at,
            execution_grant_lifetime_seconds=lifetime,
            allowed_hosts=cls._allowed_hosts_from_environment(),
        )

