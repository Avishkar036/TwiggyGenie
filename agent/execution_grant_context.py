"""Request-local, model-invisible transport context for execution grants."""

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Iterator

EXECUTION_GRANT_HEADER = "X-Twiggy-Execution-Grant"


@dataclass(frozen=True)
class _BoundGrant:
    mcp_url: str
    token: str


_CURRENT_GRANT: ContextVar[_BoundGrant | None] = ContextVar(
    "twiggy_execution_grant_transport", default=None
)


@contextmanager
def bind_execution_grant(mcp_url: str, token: str) -> Iterator[None]:
    """Bind one grant to one exact first-party MCP URL for this async context."""
    if (
        not isinstance(mcp_url, str)
        or not mcp_url
        or not isinstance(token, str)
        or not token
        or any(character.isspace() for character in token)
    ):
        raise ValueError("Execution-grant transport context is invalid.")
    reset_token: Token = _CURRENT_GRANT.set(_BoundGrant(mcp_url=mcp_url, token=token))
    try:
        yield
    finally:
        _CURRENT_GRANT.reset(reset_token)


def execution_grant_for_mcp_url(mcp_url: str) -> str | None:
    """Return a grant only for the exact URL bound by the trusted route."""
    bound = _CURRENT_GRANT.get()
    if bound is None or bound.mcp_url != mcp_url:
        return None
    return bound.token


__all__ = [
    "EXECUTION_GRANT_HEADER",
    "bind_execution_grant",
    "execution_grant_for_mcp_url",
]
