"""Environment-based settings for the separate MCP server."""

from dataclasses import dataclass
import os
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    """Runtime configuration that contains no user credentials."""

    commerce_api_base_url: str
    host: str
    port: int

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

        return cls(
            commerce_api_base_url=base_url,
            host=os.getenv("MCP_SERVER_HOST", "127.0.0.1"),
            port=port,
        )

