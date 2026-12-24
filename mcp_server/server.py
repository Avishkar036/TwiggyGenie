"""Official MCP SDK server over Streamable HTTP."""

from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp.server.mcpserver import MCPServer


server = MCPServer(name="Twiggy Genie MCP", version="0.1.0")


@server.custom_route("/health", methods=["GET"], name="health")
async def health_check(_request: Request) -> JSONResponse:
    """Public process health endpoint; no authentication is required."""
    return JSONResponse({"status": "ok"})


app = server.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
)

