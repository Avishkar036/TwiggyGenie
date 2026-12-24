"""Redact dynamic diagnostics emitted by the MCP Streamable HTTP client."""

import logging
from threading import Lock

MCP_STREAMABLE_HTTP_LOGGER = "mcp.client.streamable_http"

# Use pinned-SDK call-site metadata rather than examining message text, format
# arguments, or exception objects. Unknown/shifted call sites fail closed.
_SAFE_CALL_SITE_MESSAGES = {
    ("streamable_http_client", 889): "MCP Streamable HTTP transport opening.",
    ("handle_get_stream", 267): "MCP GET stream is not offered by the server.",
    ("handle_get_stream", 270): "MCP GET stream connected.",
    ("handle_get_stream", 294): "MCP GET stream request failed.",
    ("_handle_resumption_request", 330): "MCP resumption stream connected.",
    ("_handle_post_request", 413): "MCP request accepted asynchronously.",
    ("_handle_post_request", 458): "MCP error response fallback used.",
    ("_handle_json_response", 507): "MCP JSON response parsing failed.",
    ("_handle_sse_response", 555): "MCP SSE stream ended.",
    ("_handle_sse_response", 560): "MCP SSE stream disconnected; reconnect attempted.",
    ("_report_send_error", 584): "MCP notification or response failed.",
    ("_handle_reconnection", 676): "MCP SSE stream reconnected.",
    ("_handle_reconnection", 699): "MCP SSE stream disconnected; reconnect attempted.",
    ("post_writer", 805): "MCP Streamable HTTP writer failed.",
    ("terminate_session", 825): "MCP server does not support session termination.",
    ("terminate_session", 829): "MCP session termination timed out.",
}
_REDACTED_MESSAGE = "MCP SDK emitted a redacted diagnostic."


class MCPStreamableHTTPLogFilter(logging.Filter):
    """Keep explicitly safe static messages and erase dynamic log metadata."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Do not read/format record.msg or inspect args/exceptions: SDK messages
        # can contain tool payloads, response bodies, URLs, or request metadata.
        record.msg = _SAFE_CALL_SITE_MESSAGES.get(
            (record.funcName, record.lineno), _REDACTED_MESSAGE
        )
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


_FILTER = MCPStreamableHTTPLogFilter()
_INSTALL_LOCK = Lock()


def install_mcp_streamable_http_log_filter() -> None:
    """Install the stateless sanitizer once on the MCP HTTP client logger."""
    logger = logging.getLogger(MCP_STREAMABLE_HTTP_LOGGER)
    with _INSTALL_LOCK:
        if not any(existing is _FILTER for existing in logger.filters):
            logger.addFilter(_FILTER)
