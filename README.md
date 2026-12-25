# TwiggyGenie

## Backend and chat runtime dependencies

The FastAPI Commerce API uses `backend/requirements.txt`. The authenticated chat
route loads the LangGraph runtime on demand, so backend startup does not require
agent packages. To enable chat requests, install both `backend/requirements.txt`
and `agent/requirements.txt` in the backend runtime environment. If the agent
dependencies are absent, chat requests fail with a generic service-unavailable
response. Set `MCP_SERVER_URL` in the backend environment and replace the
`.env.example` JWT placeholder with a strong, randomly generated deployment
secret; the application rejects placeholder and weak JWT secrets.
