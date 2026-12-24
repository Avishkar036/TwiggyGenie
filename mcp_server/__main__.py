"""Run the MCP Streamable HTTP application locally."""

import uvicorn

from mcp_server.config import Settings


def main() -> None:
    settings = Settings.from_environment()
    uvicorn.run("mcp_server.server:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()

