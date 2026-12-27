from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr
from sqlalchemy import func, select

from backend.app.auth import get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import create_app
from backend.app.models import Base, ConversationSession, ConversationTurn
from backend.app.routers import agent_chat


FRONTEND_ORIGIN = "http://localhost:5173"
_GRANT_TEST_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_GRANT_PRIVATE = (_GRANT_TEST_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_GRANT_PUBLIC = (_GRANT_TEST_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_GRANT_KID = "chat-frontend-integration-test"
SETTINGS = Settings(
    _env_file=None,
    environment="development",
    jwt_secret_key=SecretStr("integration-test-secret-with-enough-entropy-32-bytes!"),
    mcp_server_url="http://mcp.integration.test/mcp",
    execution_grant_private_key=SecretStr(_GRANT_PRIVATE),
    execution_grant_active_kid=_GRANT_KID,
    execution_grant_public_keys={_GRANT_KID: _GRANT_PUBLIC},
)


@pytest.fixture
def integration_context(tmp_path):
    """Build the real ASGI routes over an isolated file-backed SQLite database."""
    database_path = tmp_path / "phase6b4-integration.sqlite"
    engine = create_database_engine(f"sqlite+pysqlite:///{database_path}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    application = create_app(cors_allowed_origins=(FRONTEND_ORIGIN,))

    def override_db():
        with factory() as session:
            yield session

    application.dependency_overrides[get_db] = override_db
    application.dependency_overrides[get_auth_settings] = lambda: SETTINGS
    try:
        with TestClient(application, raise_server_exceptions=False) as client:
            yield client, factory, database_path
    finally:
        application.dependency_overrides.clear()
        engine.dispose()


def _create_identity(client: TestClient) -> str:
    response = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": "Pune", "budget": None},
    )
    assert response.status_code == 200
    token = response.json()["access_token"]
    assert isinstance(token, str) and token
    return token


def _chat(client: TestClient, token: str, key: UUID, message: str, session_id: str | None = None):
    body = {"message": message}
    if session_id is not None:
        body["session_id"] = session_id
    return client.post(
        "/api/agent/chat",
        json=body,
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(key)},
    )


def test_asgi_chat_flow_uses_real_jwt_sqlite_persistence_and_safe_replay(
    integration_context, monkeypatch
):
    client, factory, database_path = integration_context
    assert database_path.exists()
    calls = []

    class MockGraph:
        async def ainvoke(self, state, config):
            call_number = len(calls) + 1
            calls.append((state, config))
            assert config["configurable"]["authorization"] == f"Bearer {token}"
            return {
                **state,
                "messages": [
                    *state["messages"],
                    AIMessage(content=f"[TEST DATA] mocked response {call_number}"),
                ],
                "conversation_stage": "gathering",
            }

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: MockGraph())

    # Token creation and JWT validation use the actual FastAPI endpoints/dependencies.
    token = _create_identity(client)
    unauthenticated = client.post(
        "/api/agent/chat",
        json={"message": "unauthenticated"},
        headers={"Origin": FRONTEND_ORIGIN, "Idempotency-Key": str(uuid4())},
    )
    assert unauthenticated.status_code == 401
    assert unauthenticated.headers.get("access-control-allow-origin") == FRONTEND_ORIGIN
    assert calls == []

    first_key = uuid4()
    first = _chat(client, token, first_key, "first browser turn")
    assert first.status_code == 200
    first_payload = first.json()
    session_id = first_payload["session_id"]
    assert first_payload["assistant_message"] == "[TEST DATA] mocked response 1"
    assert calls[0][0]["messages"][0].content == "first browser turn"
    assert len(calls[0][0]["messages"]) == 1

    second_key = uuid4()
    follow_up = _chat(client, token, second_key, "follow-up browser turn", session_id)
    assert follow_up.status_code == 200
    follow_up_payload = follow_up.json()
    assert follow_up_payload["session_id"] == session_id
    assert follow_up_payload["assistant_message"] == "[TEST DATA] mocked response 2"
    assert [message.content for message in calls[1][0]["messages"] if isinstance(message, HumanMessage)] == [
        "first browser turn", "follow-up browser turn"
    ]
    assert len(calls) == 2

    # Completed duplicate returns the persisted response without re-running the graph.
    replay = _chat(client, token, second_key, "follow-up browser turn", session_id)
    assert replay.status_code == 200
    assert replay.content == follow_up.content
    assert replay.json() == follow_up_payload
    assert len(calls) == 2

    # Reusing the key with a different request is a conflict, still without graph execution.
    conflict = _chat(client, token, second_key, "different payload", session_id)
    assert conflict.status_code == 409
    assert len(calls) == 2

    # A deliberate new turn without session_id starts a separate server session.
    fresh_key = uuid4()
    fresh = _chat(client, token, fresh_key, "explicitly fresh browser chat")
    assert fresh.status_code == 200
    assert fresh.json()["session_id"] != session_id
    assert [message.content for message in calls[2][0]["messages"] if isinstance(message, HumanMessage)] == [
        "explicitly fresh browser chat"
    ]
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ConversationSession)) == 2
        assert db.scalar(select(func.count()).select_from(ConversationTurn)) == 3
        saved_session = db.get(ConversationSession, UUID(session_id))
        assert saved_session is not None
        assert len(saved_session.conversation_state["messages"]) == 4


def test_uncertain_asgi_turn_is_not_retried_and_cors_rejects_unapproved_origin(
    integration_context, monkeypatch
):
    client, factory, _database_path = integration_context
    graph_calls = []

    class FailingGraph:
        async def ainvoke(self, state, config):
            graph_calls.append((state, config))
            raise RuntimeError("mocked test failure; no real MCP request")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FailingGraph())
    token = _create_identity(client)
    key = uuid4()
    first = _chat(client, token, key, "uncertain test turn")
    assert first.status_code == 503
    assert first.json() == {"detail": "Agent service is temporarily unavailable"}
    assert len(graph_calls) == 1
    duplicate = _chat(client, token, key, "uncertain test turn")
    assert duplicate.status_code == 409
    assert len(graph_calls) == 1
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(ConversationTurn.idempotency_key == str(key)))
        assert turn is not None and turn.status == "UNCERTAIN"

    allowed = client.options(
        "/api/agent/chat",
        headers={
            "Origin": FRONTEND_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type,idempotency-key",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == FRONTEND_ORIGIN
    assert allowed.headers.get("access-control-allow-credentials") != "true"

    denied = client.options(
        "/api/agent/chat",
        headers={
            "Origin": "http://unapproved.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type,idempotency-key",
        },
    )
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers
