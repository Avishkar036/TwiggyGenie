from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import SecretStr
from pydantic_settings.exceptions import SettingsError
from sqlalchemy import func, select, update

from backend.app import auth
from backend.app.auth import get_auth_settings
from backend.app.config import Settings
from backend.app.database import create_database_engine, create_session_factory, get_db
from backend.app.main import app
from backend.app.models import (
    Base,
    ConversationExecutionFence,
    ConversationSession,
    ConversationSessionTurnClaim,
    ConversationTurn,
    ConversationTurnReconciliationAudit,
    DietaryProfile,
    User,
)
from backend.app.routers import agent_chat
from backend.app.services.conversation_sessions import (
    deserialize_conversation_state,
    load_conversation_session,
    save_conversation_state as real_save_conversation_state,
)
from backend.app.services.conversation_turns import (
    ConversationExecutionFenceConflict,
    activate_conversation_execution_fence as real_activate_execution_fence,
    fingerprint_chat_request,
    reconcile_conversation_turn,
)
from agent.graph import create_agent_graph
from agent.execution_grant_context import execution_grant_for_mcp_url
from backend.app.services.execution_grants import verify_execution_grant


SECRET = "S8!rQ2#vX5$kL9@mP3&zA7^cF1*eT6wG"
_GRANT_TEST_DIR = Path(__file__).parent / "fixtures" / "execution_grant_test_keys"
_GRANT_PRIVATE = (_GRANT_TEST_DIR / "signer_a_private.pem").read_text(encoding="ascii")
_GRANT_PUBLIC = (_GRANT_TEST_DIR / "signer_a_public.pem").read_text(encoding="ascii")
_GRANT_KID = "chat-grant-test"
SETTINGS = Settings(_env_file=None, jwt_secret_key=SecretStr(SECRET),
                    mcp_server_url="http://mcp.internal/mcp",
                    execution_grant_private_key=SecretStr(_GRANT_PRIVATE),
                    execution_grant_active_kid=_GRANT_KID,
                    execution_grant_public_keys={_GRANT_KID: _GRANT_PUBLIC})


class ChatTestClient:
    """Supply unique keys to legacy single-turn tests unless explicitly overridden."""

    def __init__(self, client):
        self._client = client

    def post(self, path, *args, **kwargs):
        auto_key = kwargs.pop("_auto_idempotency_key", True)
        if path == "/api/agent/chat" and auto_key:
            headers = dict(kwargs.get("headers") or {})
            headers.setdefault("Idempotency-Key", str(uuid4()))
            kwargs["headers"] = headers
        return self._client.post(path, *args, **kwargs)


@pytest.fixture
def chat_context(tmp_path):
    engine=create_database_engine(f"sqlite+pysqlite:///{tmp_path / 'chat.sqlite'}")
    Base.metadata.create_all(engine)
    factory=create_session_factory(engine)
    def override_db():
        with factory() as session:
            yield session
    app.dependency_overrides[get_db]=override_db
    app.dependency_overrides[get_auth_settings]=lambda:SETTINGS
    try:
        with TestClient(app,raise_server_exceptions=False) as client:
            yield ChatTestClient(client),factory
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _user(factory,city="Pune"):
    user=User(dietary_profile=DietaryProfile(diet="veg",allergens=[],city=city))
    with factory() as db, db.begin():
        db.add(user)
        db.flush()
        user_id=user.id
    return user_id,auth.create_access_token(user_id,SETTINGS)


def test_chat_tool_activity_is_projected_only_from_real_tool_result_pairs():
    tool_id = "verified-tool-call"
    messages = [
        HumanMessage(content="Find vegetarian restaurants in Pune"),
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": tool_id, "name": "search_restaurants", "args": {"city": "Pune"},
        }]),
        ToolMessage(content='[{"id":"R001"}]', tool_call_id=tool_id, name="search_restaurants"),
        AIMessage(content="Verified results are available."),
    ]
    events = agent_chat._verified_tool_events(messages, start_index=1)
    assert [event.model_dump() for event in events] == [
        {"tool_name": "search_restaurants", "state": "succeeded"}
    ]
    assert agent_chat._verified_tool_events(messages[:2], start_index=1) == []
    malformed = [
        AIMessage(content="", tool_calls=[{
            "type": "tool_call", "id": "another-call", "name": "cancel_order", "args": {"order_id": "private"},
        }]),
        ToolMessage(content="private payload", tool_call_id="another-call", name="cancel_order", status="error"),
    ]
    assert [event.model_dump() for event in agent_chat._verified_tool_events(malformed, start_index=0)] == [
        {"tool_name": "cancel_order", "state": "uncertain"}
    ]
    assert "private" not in repr(agent_chat._verified_tool_events(malformed, start_index=0))


def test_chat_requires_valid_nonexpired_jwt(chat_context, monkeypatch):
    client,factory=chat_context
    graph_calls = []
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: graph_calls.append(True))
    assert client.post("/api/agent/chat",json={"message":"hello"}).status_code==401
    assert client.post("/api/agent/chat",json={"message":"hello"},headers={"Authorization":"Bearer broken"}).status_code==401
    user_id,_=_user(factory)
    expired=jwt.encode({"sub":str(user_id),"iat":datetime.now(UTC)-timedelta(hours=1),
        "exp":datetime.now(UTC)-timedelta(minutes=1),"iss":SETTINGS.jwt_issuer,"aud":SETTINGS.jwt_audience},
        SECRET,algorithm="HS256")
    assert client.post("/api/agent/chat",json={"message":"hello"},headers={"Authorization":f"Bearer {expired}"}).status_code==401
    assert graph_calls == []


def test_chat_requires_valid_idempotency_key_before_graph_execution(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    graph_calls = []
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: graph_calls.append(True))
    base_headers = {"Authorization": f"Bearer {token}"}
    missing = client.post(
        "/api/agent/chat", json={"message": "hello"}, headers=base_headers,
        _auto_idempotency_key=False,
    )
    malformed = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={**base_headers, "Idempotency-Key": "not-a-uuid"},
    )
    assert missing.status_code == malformed.status_code == 422
    assert missing.json() == malformed.json() == {"detail": "Idempotency-Key must be a valid UUID"}
    assert graph_calls == []
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ConversationTurn).where(
            ConversationTurn.user_id == user_id
        )) == 0


def test_chat_derives_order_action_only_from_exact_current_customer_turn(chat_context, monkeypatch):
    client, _factory = chat_context
    _user_id, token = _user(_factory)
    order_id = str(uuid4())
    captured_configs = []

    class ActionConfigGraph:
        async def ainvoke(self, state, config):
            captured_configs.append(dict(config["configurable"]))
            return {**state, "messages": [*state["messages"], AIMessage(content="Action handled.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: ActionConfigGraph())
    first = client.post(
        "/api/agent/chat",
        json={"message": f"Track my order {order_id.upper()}. and show its current status."},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert first.status_code == 200
    assert captured_configs[0]["trusted_order_action_kind"] == "track_order"
    assert captured_configs[0]["trusted_order_action_id"] == order_id

    second = client.post(
        "/api/agent/chat",
        json={"message": f"Track order {order_id}", "session_id": first.json()["session_id"]},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert second.status_code == 200
    assert captured_configs[1]["trusted_order_action_kind"] == "track_order"
    assert captured_configs[1]["trusted_order_action_id"] == order_id

    quoted = client.post(
        "/api/agent/chat",
        json={
            "message": f"Review this quoted text: cancel my order {order_id}",
            "session_id": first.json()["session_id"],
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert quoted.status_code == 200
    assert "trusted_order_action_kind" not in captured_configs[2]
    assert "trusted_order_action_id" not in captured_configs[2]
    with _factory() as db:
        turns = db.scalars(select(ConversationTurn).where(ConversationTurn.user_id == _user_id)).all()
        assert len(turns) == 3
        assert all(turn.status == "COMPLETED" for turn in turns)
        assert db.scalar(select(func.count()).select_from(ConversationSessionTurnClaim)) == 0


@pytest.mark.parametrize("invalid_body,sentinel", [
    ({"message": "hello", "extra_secret": "Bearer fake-extra-field-secret"}, "fake-extra-field-secret"),
    ({"message": {"private": "Bearer fake-message-secret"}}, "fake-message-secret"),
    ({"message": "hello", "session_id": "Bearer fake-session-secret"}, "fake-session-secret"),
    ({"message": "hello", "trusted_context": {"nested": {"api_key": "fake-nested-secret"}}}, "fake-nested-secret"),
])
def test_invalid_chat_bodies_have_generic_422_without_echo_or_execution(
    chat_context, monkeypatch, caplog, invalid_body, sentinel
):
    client, factory = chat_context
    user_id, token = _user(factory)
    graph_calls = []
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: graph_calls.append(True))
    response = client.post(
        "/api/agent/chat",
        json=invalid_body,
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(uuid4())},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid chat request"}
    assert sentinel not in response.text
    assert token not in response.text
    assert "mcp.internal" not in response.text
    assert sentinel not in caplog.text
    assert graph_calls == []
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ConversationTurn).where(
            ConversationTurn.user_id == user_id
        )) == 0


def test_malformed_idempotency_header_does_not_echo_header_value(chat_context, monkeypatch, caplog):
    client, factory = chat_context
    _user_id, token = _user(factory)
    sentinel = "fake-idempotency-header-secret"
    graph_calls = []
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: graph_calls.append(True))
    response = client.post(
        "/api/agent/chat",
        json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": f"Bearer {sentinel}"},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Idempotency-Key must be a valid UUID"}
    assert sentinel not in response.text
    assert token not in response.text
    assert sentinel not in caplog.text
    assert graph_calls == []


def test_chat_commits_reservation_before_graph_and_completes_atomically(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    key = uuid4()
    observed = []
    activation_sessions = []
    identities = []
    issued_grants = []
    real_activation = agent_chat.activate_conversation_execution_fence
    real_issue_grant = agent_chat.issue_execution_grant

    def capture_activation(db, **kwargs):
        result = real_activation(db, **kwargs)
        activation_sessions.append(db)
        identities.append(result)
        return result

    monkeypatch.setattr(agent_chat, "activate_conversation_execution_fence", capture_activation)

    def capture_grant_issuance(db, **kwargs):
        assert not db.in_transaction()
        identity = kwargs["identity"]
        with factory() as observer:
            fence = observer.scalar(select(ConversationExecutionFence).where(
                ConversationExecutionFence.turn_id == identity.turn_id
            ))
            assert fence is not None and fence.state == "ACTIVE"
            assert fence.execution_id == identity.execution_id
            assert fence.generation == identity.generation
        result = real_issue_grant(db, **kwargs)
        issued_grants.append((identity, result))
        return result

    monkeypatch.setattr(agent_chat, "issue_execution_grant", capture_grant_issuance)

    class FakeGraph:
        async def ainvoke(self, state, config):
            assert activation_sessions and not activation_sessions[-1].in_transaction()
            assert config["configurable"]["authorization"] == f"Bearer {token}"
            grant = execution_grant_for_mcp_url(SETTINGS.mcp_server_url)
            assert grant is not None
            assert issued_grants and issued_grants[-1][1] == grant
            claims = verify_execution_grant(grant, settings=SETTINGS)
            assert claims.user_id == user_id
            assert claims.turn_id == identities[-1].turn_id
            assert claims.execution_id == identities[-1].execution_id
            assert claims.generation == identities[-1].generation
            assert "execution_grant" not in repr(config)
            assert grant not in repr(config)
            assert grant not in repr(state)
            assert "execution_id" not in repr(config)
            assert "execution_id" not in repr(state)
            with factory() as db:
                turn = db.scalar(select(ConversationTurn).where(
                    ConversationTurn.user_id == user_id,
                    ConversationTurn.idempotency_key == str(key),
                ))
                assert turn is not None
                observed.append((turn.status, turn.session_id, turn.request_fingerprint,
                                 turn.execution_started_at is not None))
                fence = db.scalar(select(ConversationExecutionFence).where(
                    ConversationExecutionFence.turn_id == turn.id
                ))
                assert fence is not None and fence.state == "ACTIVE"
                assert fence.execution_id == identities[-1].execution_id
                assert fence.generation == identities[-1].generation
            return {**state, "messages": [*state["messages"], AIMessage(content="Saved securely.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    response = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key.hex.upper()},
    )
    assert response.status_code == 200
    assert observed == [("IN_PROGRESS", None, fingerprint_chat_request("hello", None), True)]
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == str(key),
        ))
        assert turn.status == "COMPLETED"
        assert turn.execution_started_at is not None
        assert turn.session_id == UUID(response.json()["session_id"])
        assert turn.completed_response == response.json()
        assert token not in repr(turn.completed_response)
        assert "mcp.internal" not in repr(turn.completed_response)
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "FINISHED"
        assert fence.execution_id == identities[0].execution_id
        assert fence.generation_scope_kind == "TURN"
        assert fence.session_id is None
        assert db.scalar(select(func.count()).select_from(ConversationSessionTurnClaim)) == 0


def test_existing_session_claim_is_visible_to_graph_and_released_atomically(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)
    with factory() as db:
        initial = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        initial_version = initial.version

    claim_sessions = []
    identities = []
    release_observations = []
    real_claim = agent_chat.claim_conversation_session_turn
    real_activation = agent_chat.activate_conversation_execution_fence
    real_release_in_transaction = agent_chat.release_conversation_session_turn_claim_in_transaction

    def capture_claim(db, **kwargs):
        result = real_claim(db, **kwargs)
        claim_sessions.append(db)
        return result

    def capture_activation(db, **kwargs):
        identity = real_activation(db, **kwargs)
        identities.append(identity)
        return identity

    def capture_release(db, **kwargs):
        assert db.in_transaction()
        # The route's guarded Core UPDATE is intentionally conditional. Refresh
        # the reserve-time identity-map object before observing finalization.
        db.expire_all()
        session = db.get(ConversationSession, UUID(session_id))
        turn = db.get(ConversationTurn, kwargs["turn_id"])
        claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
        assert session is not None and session.version == initial_version + 1
        assert turn is not None and turn.status == "COMPLETED"
        assert claim is not None and claim.active_turn_id == turn.id
        release_observations.append((session.version, turn.status, claim.active_turn_id))
        return real_release_in_transaction(db, **kwargs)

    monkeypatch.setattr(agent_chat, "claim_conversation_session_turn", capture_claim)
    monkeypatch.setattr(agent_chat, "activate_conversation_execution_fence", capture_activation)
    monkeypatch.setattr(
        agent_chat, "release_conversation_session_turn_claim_in_transaction", capture_release
    )

    class ExistingSessionGraph:
        async def ainvoke(self, state, config):
            assert claim_sessions and not claim_sessions[-1].in_transaction()
            with factory() as db:
                claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
                assert claim is not None
                turn = db.get(ConversationTurn, claim.active_turn_id)
                assert turn is not None and turn.status == "IN_PROGRESS"
                assert turn.session_id == UUID(session_id)
                assert turn.execution_started_at is not None
                fence = db.scalar(select(ConversationExecutionFence).where(
                    ConversationExecutionFence.turn_id == turn.id
                ))
                assert fence is not None and fence.state == "ACTIVE"
                assert fence.session_id == UUID(session_id)
                assert identities and fence.execution_id == identities[-1].execution_id
            return {**state, "messages": [
                *state["messages"], AIMessage(content="Claimed and completed.")
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: ExistingSessionGraph())
    response = client.post(
        "/api/agent/chat",
        json={"message": "continue", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(uuid4())},
    )
    assert response.status_code == 200
    assert release_observations and release_observations[0][1] == "COMPLETED"
    with factory() as db:
        saved = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        assert saved.version == initial_version + 1
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.session_id == UUID(session_id),
            ConversationTurn.status == "COMPLETED",
        ).order_by(ConversationTurn.created_at.desc()))
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "FINISHED"


def test_missing_grant_signing_config_fails_closed_before_graph(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    no_grant_settings = Settings(
        _env_file=None,
        jwt_secret_key=SecretStr(SECRET),
        mcp_server_url=SETTINGS.mcp_server_url,
    )
    monkeypatch.setitem(app.dependency_overrides, get_auth_settings, lambda: no_grant_settings)
    graph_calls = []

    class NeverInvokedGraph:
        async def ainvoke(self, *_args, **_kwargs):
            graph_calls.append(True)
            raise AssertionError("graph must not run without a grant signer")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: NeverInvokedGraph())
    response = client.post(
        "/api/agent/chat",
        json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(uuid4())},
    )

    assert response.status_code == 503
    assert graph_calls == []
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(ConversationTurn.user_id == user_id))
        assert turn is not None and turn.status == "UNCERTAIN"
        assert turn.execution_started_at is not None
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "REVOKED"


def test_fence_activation_failure_prevents_graph_and_cleans_unstarted_turn(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    key = uuid4()
    graph_calls = []

    class NeverGraph:
        async def ainvoke(self, state, config):
            graph_calls.append(True)
            raise AssertionError("graph must not execute")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: NeverGraph())

    def fail_activation(*args, **kwargs):
        raise ConversationExecutionFenceConflict("safe conflict")

    monkeypatch.setattr(agent_chat, "activate_conversation_execution_fence", fail_activation)
    response = client.post(
        "/api/agent/chat", json={"message": "fence activation failure"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(key)},
    )
    assert response.status_code == 409
    assert graph_calls == []
    with factory() as db:
        assert db.scalar(select(ConversationTurn.id).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == str(key),
        )) is None


def test_ambiguous_fence_activation_commit_never_runs_or_replays(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)
    key = uuid4()
    graph_calls = []
    activation_committed = []

    class NeverGraph:
        async def ainvoke(self, state, config):
            graph_calls.append(True)
            raise AssertionError("ambiguous fence activation must not invoke graph")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: NeverGraph())

    def commit_then_raise(db, **kwargs):
        real_activate_execution_fence(db, **kwargs)
        activation_committed.append(True)
        raise RuntimeError("simulated lost acknowledgement")

    monkeypatch.setattr(
        agent_chat, "activate_conversation_execution_fence", commit_then_raise
    )
    response = client.post(
        "/api/agent/chat",
        json={"message": "fence acknowledgement lost", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(key)},
    )
    assert response.status_code == 503
    assert activation_committed == [True]
    assert graph_calls == []
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == str(key),
        ))
        assert turn is not None
        assert turn.status == "UNCERTAIN"
        assert turn.execution_started_at is not None
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "REVOKED"
        claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
        assert claim is not None and claim.active_turn_id == turn.id
    retry = client.post(
        "/api/agent/chat",
        json={"message": "fence acknowledgement lost", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(key)},
    )
    assert retry.status_code == 409
    assert graph_calls == []


def test_reconciled_idempotency_key_is_conflict_without_graph_execution(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    key = uuid4()
    message = "do not execute this reconciled request"
    fingerprint = fingerprint_chat_request(message, None)
    with factory.begin() as db:
        turn = ConversationTurn(
            user_id=user_id,
            idempotency_key=str(key),
            request_fingerprint=fingerprint,
            session_id=None,
            status="IN_PROGRESS",
        )
        db.add(turn)
        db.flush()
        turn_id = turn.id
    with factory() as db:
        reconcile_conversation_turn(
            db,
            user_id=user_id,
            turn_id=turn_id,
            expected_status="IN_PROGRESS",
            operator_id="operator-42",
            reason_code="OPERATOR_REVIEW_COMPLETE",
            evidence_reference="INC-2026-42",
        )

    graph_calls = []

    class NeverGraph:
        async def ainvoke(self, state, config):
            graph_calls.append(True)
            raise AssertionError("reconciled duplicate must never enter graph")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: NeverGraph())
    response = client.post(
        "/api/agent/chat",
        json={"message": message},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(key)},
    )
    assert response.status_code == 409
    assert response.json() == {
        "detail": "This Idempotency-Key has already been used for a chat turn"
    }
    assert graph_calls == []
    with factory() as db:
        saved = db.get(ConversationTurn, turn_id)
        assert saved.status == "RECONCILED"
        assert saved.completed_response is None
        assert db.scalar(select(func.count()).select_from(ConversationSession)) == 0


def test_reconciliation_racing_chat_completion_cannot_be_overwritten(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)
    with factory() as db:
        before = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        version_before = before.version
        state_before = before.conversation_state
    key = str(uuid4())
    graph_calls = []

    class ReconcileDuringGraph:
        async def ainvoke(self, state, config):
            graph_calls.append(True)
            with factory() as db:
                turn = db.scalar(select(ConversationTurn).where(
                    ConversationTurn.user_id == user_id,
                    ConversationTurn.status == "IN_PROGRESS",
                    ConversationTurn.session_id == UUID(session_id),
                ))
                assert turn is not None and turn.execution_started_at is not None
                turn_id = turn.id
            with factory() as db:
                reconcile_conversation_turn(
                    db,
                    user_id=user_id,
                    turn_id=turn_id,
                    expected_status="IN_PROGRESS",
                    operator_id="operator-42",
                    reason_code="OPERATOR_REVIEW_COMPLETE",
                    evidence_reference="INC-2026-42",
                )
            return {**state, "messages": [
                *state["messages"], AIMessage(content="Must not be finalized.")
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: ReconcileDuringGraph())
    response = client.post(
        "/api/agent/chat",
        json={"message": "race with reconciliation", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert response.status_code == 409
    assert graph_calls == [True]
    with factory() as db:
        session = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == key,
        ))
        audit = db.scalar(select(ConversationTurnReconciliationAudit).where(
            ConversationTurnReconciliationAudit.turn_id == turn.id,
        ))
        assert session.version == version_before
        assert session.conversation_state == state_before
        assert turn.status == "RECONCILED"
        assert turn.completed_response is None
        assert audit is not None and audit.prior_status == "IN_PROGRESS"
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None


@pytest.mark.parametrize("same_payload", [True, False])
def test_duplicate_idempotency_key_never_executes_graph_twice(chat_context, monkeypatch, same_payload):
    client, factory = chat_context
    _user_id, token = _user(factory)
    key = str(uuid4())
    calls = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            calls.append(True)
            return {**state, "messages": [*state["messages"], AIMessage(content="First run only.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post(
        "/api/agent/chat", json={"message": "same request"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    second_message = "same request" if same_payload else "different request"
    second_body = {"message": second_message}
    if not same_payload:
        # Fingerprint mismatch takes precedence over later resource validation.
        second_body["session_id"] = str(uuid4())
    second = client.post(
        "/api/agent/chat", json=second_body,
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert first.status_code == 200, first.text
    if same_payload:
        assert second.status_code == 200
        assert second.content == first.content
    else:
        assert second.status_code == 409
        assert second.json() == {"detail": "This Idempotency-Key has already been used for a chat turn"}
    assert len(calls) == 1


def test_concurrent_identical_idempotency_key_invokes_graph_at_most_once(chat_context, monkeypatch):
    client, factory = chat_context
    _user_id, token = _user(factory)
    key = str(uuid4())
    graph_started = Event()
    release_graph = Event()
    calls = []
    call_lock = Lock()

    class SlowGraph:
        async def ainvoke(self, state, config):
            with call_lock:
                calls.append(True)
            graph_started.set()
            assert await asyncio.to_thread(release_graph.wait, 10)
            return {**state, "messages": [*state["messages"], AIMessage(content="One execution.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: SlowGraph())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(
            client.post, "/api/agent/chat", json={"message": "same"},
            headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
        )
        assert graph_started.wait(timeout=5)
        duplicate_future = pool.submit(
            client.post, "/api/agent/chat", json={"message": "same"},
            headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
        )
        duplicate = duplicate_future.result(timeout=5)
        release_graph.set()
        first = first_future.result(timeout=10)
    assert first.status_code == 200, first.text
    assert duplicate.status_code == 409, duplicate.text
    assert len(calls) == 1
    replay = client.post(
        "/api/agent/chat", json={"message": "same"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert replay.status_code == 200
    assert replay.content == first.content
    assert len(calls) == 1


def test_completed_new_session_turn_replays_exact_snapshot_with_canonical_key(chat_context, monkeypatch):
    client, factory = chat_context
    _user_id, token = _user(factory)
    key = uuid4()
    calls = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            calls.append(True)
            return {**state, "messages": [
                *state["messages"], AIMessage(content="A saved answer.", id="saved-answer"),
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(key)},
    )
    assert first.status_code == 200
    replay = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key.hex.upper()},
    )
    assert replay.status_code == 200
    assert replay.content == first.content
    assert len(calls) == 1
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.idempotency_key == str(key)
        ))
        session = db.get(ConversationSession, UUID(first.json()["session_id"]))
        assert turn is not None and turn.status == "COMPLETED"
        assert session.version == 1
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "FINISHED"
        assert db.scalar(select(func.count()).select_from(ConversationSessionTurnClaim)) == 0


def test_existing_session_replay_after_later_turn_preserves_response_and_history(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    with factory.begin() as db:
        session = ConversationSession(
            user_id=user_id,
            conversation_state={"messages": []},
            version=1,
        )
        db.add(session)
        db.flush()
        session_id = session.id
    first_key = uuid4()
    later_key = uuid4()
    calls = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            human = next(message.content for message in reversed(state["messages"])
                         if getattr(message, "type", None) == "human")
            calls.append(human)
            return {**state, "messages": [
                *state["messages"], AIMessage(content=f"answer:{human}")
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post(
        "/api/agent/chat",
        json={"message": "first turn", "session_id": str(session_id)},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(first_key)},
    )
    later = client.post(
        "/api/agent/chat",
        json={"message": "later turn", "session_id": str(session_id)},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": str(later_key)},
    )
    assert first.status_code == later.status_code == 200
    with factory() as db:
        before_replay = db.get(ConversationSession, session_id)
        saved_version = before_replay.version
        saved_state = before_replay.conversation_state
    replay = client.post(
        "/api/agent/chat",
        json={"message": "first turn", "session_id": str(session_id)},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": first_key.hex.upper()},
    )
    assert replay.status_code == 200
    assert replay.content == first.content
    assert replay.content != later.content
    assert calls == ["first turn", "later turn"]
    with factory() as db:
        after_replay = db.get(ConversationSession, session_id)
        assert after_replay.version == saved_version == 3
        assert after_replay.conversation_state == saved_state
        assert db.get(ConversationSessionTurnClaim, session_id) is None
        first_turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.idempotency_key == str(first_key)
        ))
        assert first_turn.status == "COMPLETED"
        first_fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == first_turn.id
        ))
        assert first_fence is not None and first_fence.state == "FINISHED"


def test_replay_payload_or_session_mismatch_returns_409_before_execution(chat_context, monkeypatch):
    client, factory = chat_context
    _user_id, token = _user(factory)
    key = str(uuid4())
    calls = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            calls.append(True)
            return {**state, "messages": [*state["messages"], AIMessage(content="Saved.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post(
        "/api/agent/chat", json={"message": "original"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert first.status_code == 200
    for body in (
        {"message": "changed"},
        {"message": "original", "session_id": str(uuid4())},
    ):
        conflict = client.post(
            "/api/agent/chat", json=body,
            headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
        )
        assert conflict.status_code == 409
    assert len(calls) == 1


@pytest.mark.parametrize("turn_status", ["IN_PROGRESS", "UNCERTAIN"])
def test_noncompleted_duplicate_turn_does_not_execute_graph(chat_context, monkeypatch, turn_status):
    client, factory = chat_context
    user_id, token = _user(factory)
    key = uuid4()
    with factory.begin() as db:
        db.add(ConversationTurn(
            user_id=user_id,
            idempotency_key=str(key),
            request_fingerprint=fingerprint_chat_request("pending turn", None),
            session_id=None,
            status=turn_status,
        ))
    calls = []
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: calls.append(True))
    response = client.post(
        "/api/agent/chat", json={"message": "pending turn"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key.hex.upper()},
    )
    assert response.status_code == 409
    assert calls == []


def test_malformed_completed_snapshot_fails_closed_without_execution(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    key = str(uuid4())
    calls = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            calls.append(True)
            return {**state, "messages": [*state["messages"], AIMessage(content="Saved.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post(
        "/api/agent/chat", json={"message": "snapshot"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert first.status_code == 200
    session_id = UUID(first.json()["session_id"])
    with factory.begin() as db:
        db.execute(
            update(ConversationTurn)
            .where(ConversationTurn.idempotency_key == key, ConversationTurn.user_id == user_id)
            .values(completed_response={
                "session_id": str(session_id),
                "assistant_message": "Saved.",
                "sensitive_extra": "must not return",
            })
        )
    for mismatched_body in (
        {"message": "different snapshot"},
        {"message": "snapshot", "session_id": str(uuid4())},
    ):
        conflict = client.post(
            "/api/agent/chat", json=mismatched_body,
            headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
        )
        assert conflict.status_code == 409
        assert "must not return" not in conflict.text
    replay = client.post(
        "/api/agent/chat", json={"message": "snapshot"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert replay.status_code == 503
    assert replay.json() == {"detail": "Agent service is temporarily unavailable"}
    assert "must not return" not in replay.text
    assert len(calls) == 1
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == key,
        ))
        session = db.get(ConversationSession, session_id)
        assert turn.status == "COMPLETED"
        assert session.version == 1
        assert db.get(ConversationSessionTurnClaim, session_id) is None


def test_different_users_can_use_same_idempotency_key_isolated(chat_context, monkeypatch):
    client, factory = chat_context
    user_a, token_a = _user(factory, "Pune")
    user_b, token_b = _user(factory, "Mumbai")
    key = str(uuid4())
    seen = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            text = next(message.content for message in state["messages"] if getattr(message, "type", None) == "human")
            seen.append((config["configurable"]["authorization"], text))
            return {**state, "messages": [*state["messages"], AIMessage(content=f"reply:{text}")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post("/api/agent/chat", json={"message": "same request"},
                        headers={"Authorization": f"Bearer {token_a}", "Idempotency-Key": key})
    second = client.post("/api/agent/chat", json={"message": "same request"},
                         headers={"Authorization": f"Bearer {token_b}", "Idempotency-Key": key})
    assert first.status_code == second.status_code == 200
    assert set(seen) == {
        (f"Bearer {token_a}", "same request"),
        (f"Bearer {token_b}", "same request"),
    }
    assert first.json()["session_id"] != second.json()["session_id"]
    with factory() as db:
        rows = db.scalars(select(ConversationTurn).where(
            ConversationTurn.idempotency_key == key
        )).all()
        assert {row.user_id for row in rows} == {user_a, user_b}


def test_graph_factory_failure_releases_unstarted_reservation(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    key = str(uuid4())
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: (_ for _ in ()).throw(RuntimeError("private")))
    response = client.post(
        "/api/agent/chat", json={"message": "before graph"},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == key,
        )) == 0


def test_graph_factory_failure_cleans_only_its_existing_session_claim(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)
    key = str(uuid4())
    monkeypatch.setattr(
        agent_chat,
        "create_agent_graph",
        lambda: (_ for _ in ()).throw(RuntimeError("private graph setup failure")),
    )
    response = client.post(
        "/api/agent/chat",
        json={"message": "before graph", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    with factory() as db:
        assert db.scalar(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == key,
        )) is None
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None
        saved = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        assert saved.version == 1


def test_chat_rejects_extra_fields(chat_context):
    client,factory=chat_context
    _,token=_user(factory)
    for extra in ({"user_id":"x"},{"trusted_delivery_location":{"latitude":1,"longitude":2}},
                  {"trusted_selected_dish_ids":["D0001"]},{"conversation_state":{}},{"configurable":{}}):
        response=client.post("/api/agent/chat",json={"message":"hello",**extra},headers={"Authorization":f"Bearer {token}"})
        assert response.status_code==422


def test_chat_rejects_blank_message(chat_context):
    client, factory = chat_context
    _, token = _user(factory)
    response = client.post(
        "/api/agent/chat", json={"message": " \t "},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(("summary", "reason_code"), [
    pytest.param("Preview summary: 18.5204, 73.8567", "coordinate_pattern", id="coordinates"),
    pytest.param("Delivery to 12 Main Street", "address_pattern", id="address"),
    pytest.param("Bearer test-only-secret-value", "credential_pattern", id="credential"),
    pytest.param("confirmation_id: test-only-confirmation-value", "sensitive_field", id="confirmation"),
])
def test_sensitive_response_validation_logs_only_safe_reason_code(chat_context, monkeypatch, caplog, summary, reason_code):
    client, factory = chat_context
    _, token = _user(factory, "Pune")

    class FakeGraph:
        async def ainvoke(self, state, config):
            return {"messages": [*state["messages"], AIMessage(content=summary)],
                    "conversation_stage": "responding"}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    caplog.set_level(logging.ERROR, logger="agent.chat_diagnostics")
    response = client.post("/api/agent/chat", json={"message": "Preview my cart"},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 503
    failure_lines = [line for line in caplog.text.splitlines() if "event=validation_failure" in line]
    assert len(failure_lines) == 1
    assert f"reason_code={reason_code}" in failure_lines[0]
    assert "correlation_id=" in failure_lines[0] and "stage=response_validation" in failure_lines[0]
    assert "exception_class=InvalidConversationState" in failure_lines[0]
    assert "exception_category=state_validation" in failure_lines[0]
    assert "commerce_mutation_confirmed=false" in failure_lines[0]
    assert "finalization_committed=false" in failure_lines[0]
    assert summary not in caplog.text


def test_chat_builds_server_config_and_returns_minimal_response(chat_context,monkeypatch):
    client,factory=chat_context
    _,token=_user(factory,"Pune")
    seen={}
    class FakeGraph:
        async def ainvoke(self,state,config):
            seen["messages"]=state["messages"]
            seen["config"]=config
            return {"messages":[*state["messages"],AIMessage(content="Which dish do you prefer?")],
                    "conversation_stage":"clarification","pending_clarification_question":"Which dish do you prefer?",
                    "missing_required_information":["dish_id"]}
    monkeypatch.setattr(agent_chat,"create_agent_graph",lambda:FakeGraph())
    response=client.post("/api/agent/chat",json={"message":"Find pizza"},headers={"Authorization":f"Bearer {token}"})
    assert response.status_code==200
    body=response.json()
    assert set(body)=={"session_id","assistant_message","conversation_stage","pending_clarification_question","missing_required_information","tool_events"}
    assert body["session_id"]
    assert body["assistant_message"]=="Which dish do you prefer?"
    cfg=seen["config"]["configurable"]
    assert cfg=={"mcp_url":"http://mcp.internal/mcp","authorization":f"Bearer {token}",
                 "trusted_profile_city":"Pune","supported_cities":SETTINGS.supported_cities,
                 "trusted_profile_diet":"veg","trusted_profile_allergens":(),"trusted_profile_budget":None,
                 "saved_delivery_location_available":False, "trusted_order_confirmation_available":False, "trusted_order_placement_approved":False, "trusted_high_value_preview_acknowledged":False, "high_value_acknowledged":False}
    assert len(seen["messages"])==1 and isinstance(seen["messages"][0],HumanMessage)
    serialized=response.text+repr(seen["messages"])
    assert token not in serialized and "mcp.internal" not in serialized and "user_id" not in body


@pytest.mark.anyio
@pytest.mark.parametrize("tool_name,args",[("preview_order",{"delivery_latitude":1,"delivery_longitude":2}),
                                           ("add_to_cart",{"dish_id":"D0001","quantity":1})])
async def test_chat_graph_blocks_preview_and_cart_without_server_provenance(chat_context,monkeypatch,tool_name,args):
    from langchain_core.messages import AIMessage
    from agent.tools import cart,orders
    client,factory=chat_context
    _,token=_user(factory)
    called=[]
    async def fake_call(*a,**kw): called.append(a); raise AssertionError("MCP must not be reached")
    monkeypatch.setattr(cart,"call_mcp_tool",fake_call)
    monkeypatch.setattr(orders,"call_mcp_tool",fake_call)
    responses=[AIMessage(content="",tool_calls=[{"type":"tool_call","name":tool_name,"args":args,"id":"blocked-call"}]),
               AIMessage(content="Please provide the required verified details?")]
    class Model:
        def bind_tools(self,_tools): return self
        async def ainvoke(self,_messages): return responses.pop(0)
    monkeypatch.setattr(agent_chat,"create_agent_graph",lambda:create_agent_graph(model=Model()))
    response=client.post("/api/agent/chat",json={"message":"continue"},headers={"Authorization":f"Bearer {token}"})
    assert not called
    if tool_name == "preview_order":
        assert response.status_code == 200
        assert "Set a validated delivery point" in response.json()["assistant_message"]
    else:
        assert response.status_code == 200


def test_chat_authentication_isolated_between_users(chat_context,monkeypatch):
    client,factory=chat_context
    _,token_a=_user(factory,"Pune")
    _,token_b=_user(factory,"Mumbai")
    observed=[]
    class FakeGraph:
        async def ainvoke(self,state,config):
            observed.append((config["configurable"]["authorization"],config["configurable"].get("trusted_profile_city"),state["messages"][0].content))
            return {"messages":[*state["messages"], AIMessage(content="ok")]}
    monkeypatch.setattr(agent_chat,"create_agent_graph",lambda:FakeGraph())
    for token,message in ((token_a,"A"),(token_b,"B")):
        assert client.post("/api/agent/chat",json={"message":message},headers={"Authorization":f"Bearer {token}"}).status_code==200
    assert observed==[(f"Bearer {token_a}","Pune","A"),(f"Bearer {token_b}","Mumbai","B")]


def test_unsupported_profile_city_is_not_passed_as_trusted_context(chat_context, monkeypatch):
    client, factory = chat_context
    _, token = _user(factory, "NotAConfiguredCity")
    observed = {}

    class FakeGraph:
        async def ainvoke(self, state, config):
            observed.update(config["configurable"])
            return {"messages": [*state["messages"], AIMessage(content="Which city should I search in?")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    response = client.post(
        "/api/agent/chat", json={"message": "Find a restaurant"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert "trusted_profile_city" not in observed


@pytest.mark.anyio
async def test_custom_backend_city_list_is_used_and_explicit_city_beats_profile(chat_context, monkeypatch):
    from agent.tools import restaurants

    client, factory = chat_context
    _, token = _user(factory, "Mumbai")
    custom = SETTINGS.model_copy(update={"supported_cities": ("Jaipur", "Mumbai")})
    app.dependency_overrides[get_auth_settings] = lambda: custom
    calls = []

    async def fake_search(_url, _token, name, args):
        calls.append((name, args))
        return type("Result", (), {"is_error": False, "structured_content": [], "content": []})()

    monkeypatch.setattr(restaurants, "call_mcp_tool", fake_search)

    class Model:
        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, _messages):
            if not calls:
                from langchain_core.messages import AIMessage
                return AIMessage(content="", tool_calls=[{
                    "type": "tool_call", "name": "search_restaurants", "args": {"city": "Jaipur"}, "id": "jaipur-search"
                }])
            from langchain_core.messages import AIMessage
            return AIMessage(content="Searching in Jaipur.")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=Model()))
    response = client.post(
        "/api/agent/chat", json={"message": "Find pizza in Jaipur"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert calls == [("search_restaurants", {"skip": 0, "limit": 20, "city": "Jaipur"})]


def test_unsupported_explicit_city_is_not_replaced_by_profile_city(chat_context, monkeypatch):
    from langchain_core.messages import AIMessage

    client, factory = chat_context
    _, token = _user(factory, "Mumbai")
    custom = SETTINGS.model_copy(update={"supported_cities": ("Mumbai",)})
    app.dependency_overrides[get_auth_settings] = lambda: custom
    model_calls = []

    class Model:
        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, _messages):
            model_calls.append(True)
            return AIMessage(content="unexpected model call")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=Model()))
    response = client.post(
        "/api/agent/chat", json={"message": "Find pizza in Jaipur"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json()["assistant_message"] == "Which supported city should I search in?"
    assert model_calls == []


def test_graph_http_exception_is_hidden(chat_context, monkeypatch):
    from fastapi import HTTPException

    client, factory = chat_context
    _, token = _user(factory)

    class BrokenGraph:
        async def ainvoke(self, *_args, **_kwargs):
            raise HTTPException(status_code=418, detail=f"Bearer {token} private internal URL")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: BrokenGraph())
    response = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    assert token not in response.text and "private internal URL" not in response.text


def test_invalid_mcp_url_is_rejected_before_graph_or_network(chat_context, monkeypatch):
    client, factory = chat_context
    _, token = _user(factory)
    invalid = SETTINGS.model_copy(update={"mcp_server_url": "http://host:/mcp"})
    app.dependency_overrides[get_auth_settings] = lambda: invalid
    graph_calls = []
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: graph_calls.append(True))
    response = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    assert graph_calls == []
    assert "host" not in response.text


def test_concurrent_authenticated_chat_requests_are_isolated(chat_context, monkeypatch):
    client, factory = chat_context
    _, token_a = _user(factory, "Pune")
    _, token_b = _user(factory, "Mumbai")
    seen = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            token = config["configurable"]["authorization"]
            city = config["configurable"].get("trusted_profile_city")
            message = state["messages"][0].content
            seen.append((token, city, message))
            from langchain_core.messages import AIMessage
            return {"messages": [*state["messages"], AIMessage(content=f"{message}:{city}")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(client.post, "/api/agent/chat", json={"message": "alpha"},
                               headers={"Authorization": f"Bearer {token_a}"})
        future_b = pool.submit(client.post, "/api/agent/chat", json={"message": "beta"},
                               headers={"Authorization": f"Bearer {token_b}"})
        response_a, response_b = future_a.result(), future_b.result()
    assert response_a.status_code == response_b.status_code == 200
    assert response_a.json()["assistant_message"] == "alpha:Pune"
    assert response_b.json()["assistant_message"] == "beta:Mumbai"
    assert set(seen) == {(f"Bearer {token_a}", "Pune", "alpha"), (f"Bearer {token_b}", "Mumbai", "beta")}


@pytest.mark.parametrize("cities", [(), [], "Pune", ("Pune", " "), ("Pune", "pune")])
def test_supported_city_configuration_rejects_empty_or_malformed_values(cities):
    with pytest.raises(ValueError):
        Settings(_env_file=None, jwt_secret_key=SecretStr(SECRET), supported_cities=cities)


def test_unparseable_supported_city_environment_fails_closed(chat_context, monkeypatch):
    client, factory = chat_context
    _, token = _user(factory)
    graph_calls = []

    def invalid_settings():
        raise SettingsError("malformed SUPPORTED_CITIES")

    monkeypatch.setattr(auth, "get_settings", invalid_settings)
    app.dependency_overrides[get_auth_settings] = lambda: auth.get_auth_settings()
    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: graph_calls.append(True))
    response = client.post(
        "/api/agent/chat", json={"message": "hello"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication is not configured"}
    assert "malformed SUPPORTED_CITIES" not in response.text
    assert graph_calls == []


def test_chat_hides_agent_failures(chat_context,monkeypatch):
    client,factory=chat_context
    _,token=_user(factory)
    class Broken:
        async def ainvoke(self,*args,**kwargs): raise RuntimeError(f"Bearer {token} private traceback")
    monkeypatch.setattr(agent_chat,"create_agent_graph",lambda:Broken())
    response=client.post("/api/agent/chat",json={"message":"hello"},headers={"Authorization":f"Bearer {token}"})
    assert response.status_code==503
    assert token not in response.text and "traceback" not in response.text


def test_new_chat_creates_server_owned_session_and_persists_state(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory, "Pune")
    observed = []
    graph_results = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            observed.append((state, config["configurable"]))
            result = {**state, "messages": [*state["messages"], AIMessage(content="Hello from Genie.")],
                      "conversation_stage": "responding"}
            graph_results.append(result)
            return result

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    response = client.post(
        "/api/agent/chat", json={"message": "Hello"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, f"status={response.status_code} body={response.text} graph_calls={len(observed)}"
    body = response.json()
    assert body["assistant_message"] == "Hello from Genie."
    assert body["session_id"]
    assert "authorization" in observed[0][1]
    session_id = UUID(body["session_id"])
    with factory() as db:
        row = load_conversation_session(db, session_id=session_id, user_id=user_id,
                                        supported_cities=SETTINGS.supported_cities)
        restored = deserialize_conversation_state(row.conversation_state,
                                                  supported_cities=SETTINGS.supported_cities)
        assert row.version == 1
        assert [message.content for message in restored["messages"]] == ["Hello", "Hello from Genie."]
        assert [message.id for message in restored["messages"]] == [
            message.id for message in graph_results[0]["messages"]
        ]
        assert all(isinstance(message.id, str) and message.id for message in restored["messages"])


def test_missing_and_cross_user_sessions_return_same_not_found(chat_context, monkeypatch):
    client, factory = chat_context
    owner_id, owner_token = _user(factory)
    other_user_id, other_token = _user(factory)
    graph_calls = []
    class FakeGraph:
        async def ainvoke(self, state, config):
            graph_calls.append(True)
            return {**state, "messages": [*state["messages"], AIMessage(content="Started.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    created = client.post("/api/agent/chat", json={"message": "start"},
                          headers={"Authorization": f"Bearer {owner_token}"})
    assert created.status_code == 200
    session_id = created.json()["session_id"]
    with factory() as db:
        turn_count_before = db.scalar(select(func.count()).select_from(ConversationTurn))
    wrong_owner = client.post("/api/agent/chat", json={"message": "other", "session_id": session_id},
                              headers={"Authorization": f"Bearer {other_token}"})
    missing = client.post("/api/agent/chat", json={"message": "missing", "session_id": str(uuid4())},
                          headers={"Authorization": f"Bearer {owner_token}"})
    assert wrong_owner.status_code == missing.status_code == 404
    assert wrong_owner.json() == missing.json() == {"detail": "Conversation session was not found"}
    assert str(owner_id) not in wrong_owner.text
    assert len(graph_calls) == 1
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ConversationTurn)) == turn_count_before
        assert db.scalar(select(func.count()).select_from(ConversationTurn).where(
            ConversationTurn.user_id == other_user_id
        )) == 0
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None


def test_city_clarification_continues_across_http_turns_without_duplicate_messages(chat_context, monkeypatch):
    client, factory = chat_context
    _user_id, token = _user(factory, "NotSupported")
    model_inputs = []

    class Model:
        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, messages):
            model_inputs.append(messages)
            return AIMessage(content="Continuing your pizza request in Pune.")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: create_agent_graph(model=Model()))
    first = client.post("/api/agent/chat", json={"message": "I want pizza."},
                        headers={"Authorization": f"Bearer {token}"})
    assert first.status_code == 200
    assert first.json()["assistant_message"] == "Which city should I search in?"
    session_id = first.json()["session_id"]

    second = client.post("/api/agent/chat", json={"message": "Pune", "session_id": session_id},
                         headers={"Authorization": f"Bearer {token}"})
    assert second.status_code == 200
    assert second.json()["assistant_message"] == "Continuing your pizza request in Pune.", (
        f"response={second.json()} model_inputs={[[getattr(message, 'content', None) for message in row] for row in model_inputs]}"
    )
    assert [m.content for m in model_inputs[0] if getattr(m, "type", None) == "human"] == [
        "I want pizza.", "Pune"
    ]
    with factory() as db:
        row = load_conversation_session(db, session_id=UUID(session_id), user_id=_user_id,
                                        supported_cities=SETTINGS.supported_cities)
        state = deserialize_conversation_state(row.conversation_state, supported_cities=SETTINGS.supported_cities)
    assert [getattr(message, "content", None) for message in state["messages"]] == [
        "I want pizza.", "Which city should I search in?", "Pune",
        "Continuing your pizza request in Pune.",
    ]
    assert state["known_request_details"] == {"city": "Pune"}
    assert state["pending_clarification_question"] is None


def test_two_users_keep_separate_session_history_and_server_auth_context(chat_context, monkeypatch):
    client, _factory = chat_context
    _user_a, token_a = _user(_factory, "Pune")
    _user_b, token_b = _user(_factory, "Mumbai")
    seen = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            seen.append((config["configurable"]["authorization"],
                         config["configurable"].get("trusted_profile_city"),
                         [message.content for message in state["messages"] if getattr(message, "type", None) == "human"]))
            return {**state, "messages": [*state["messages"], AIMessage(content="Turn saved.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    a1 = client.post("/api/agent/chat", json={"message": "A first"},
                     headers={"Authorization": f"Bearer {token_a}"})
    b1 = client.post("/api/agent/chat", json={"message": "B first"},
                     headers={"Authorization": f"Bearer {token_b}"})
    a2 = client.post("/api/agent/chat", json={"message": "A follow-up", "session_id": a1.json()["session_id"]},
                     headers={"Authorization": f"Bearer {token_a}"})
    b2 = client.post("/api/agent/chat", json={"message": "B follow-up", "session_id": b1.json()["session_id"]},
                     headers={"Authorization": f"Bearer {token_b}"})
    assert all(response.status_code == 200 for response in (a1, b1, a2, b2))
    assert seen[2] == (f"Bearer {token_a}", "Pune", ["A first", "A follow-up"])
    assert seen[3] == (f"Bearer {token_b}", "Mumbai", ["B first", "B follow-up"])


def test_stale_session_version_returns_409_without_retry(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    calls = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            calls.append(state)
            return {**state, "messages": [*state["messages"], AIMessage(content="Saved turn.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    first = client.post("/api/agent/chat", json={"message": "first"},
                        headers={"Authorization": f"Bearer {token}"})
    session_id = UUID(first.json()["session_id"])
    key = str(uuid4())
    uncertainty_errors = []
    uncertainty_tx_states = []
    real_uncertainty = agent_chat.mark_conversation_turn_uncertain_and_revoke_fence

    def capture_uncertainty(*args, **kwargs):
        uncertainty_tx_states.append(args[0].in_transaction())
        try:
            return real_uncertainty(*args, **kwargs)
        except Exception as exc:
            uncertainty_errors.append(type(exc).__name__ + ": " + str(exc))
            raise

    monkeypatch.setattr(agent_chat, "mark_conversation_turn_uncertain_and_revoke_fence", capture_uncertainty)

    def stale_save(db, **kwargs):
        return real_save_conversation_state(db, **{**kwargs, "expected_version": kwargs["expected_version"] + 1})

    monkeypatch.setattr(agent_chat, "save_conversation_state", stale_save)
    response = client.post("/api/agent/chat", json={"message": "second", "session_id": str(session_id)},
                           headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key})
    assert response.status_code == 409
    assert response.json() == {"detail": "Conversation session was updated; submit the turn again"}
    assert len(calls) == 2  # One graph execution per request; no retry after conflict.
    assert uncertainty_tx_states == [False]
    assert uncertainty_errors == []
    with factory() as db:
        row = load_conversation_session(db, session_id=session_id, user_id=user_id)
        state = deserialize_conversation_state(row.conversation_state)
    assert row.version == 1
    assert "second" not in [message.content for message in state["messages"]]
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(ConversationTurn.idempotency_key == key))
        assert turn.status == "UNCERTAIN"
        claim = db.get(ConversationSessionTurnClaim, session_id)
        assert claim is not None and claim.active_turn_id == turn.id
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "REVOKED"


def test_existing_session_graph_failure_marks_uncertain_and_keeps_claim(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)
    with factory() as db:
        before = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        version_before = before.version
        state_before = before.conversation_state
    key = str(uuid4())

    class FailingGraph:
        async def ainvoke(self, state, config):
            with factory() as db:
                claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
                assert claim is not None
                turn = db.get(ConversationTurn, claim.active_turn_id)
                assert turn is not None and turn.status == "IN_PROGRESS"
            raise RuntimeError("private tool outcome")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FailingGraph())
    response = client.post(
        "/api/agent/chat",
        json={"message": "may have changed cart", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(ConversationTurn.idempotency_key == key))
        claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
        after = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        assert turn is not None and turn.status == "UNCERTAIN"
        assert claim is not None and claim.active_turn_id == turn.id
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert fence is not None and fence.state == "REVOKED"
        assert after.version == version_before
        assert after.conversation_state == state_before


def test_finalization_failure_rolls_back_completion_then_revokes_fence(chat_context, monkeypatch):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)
    with factory() as db:
        before = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        state_before = before.conversation_state
        version_before = before.version

    class SuccessfulGraph:
        async def ainvoke(self, state, config):
            return {**state, "messages": [*state["messages"], AIMessage(content="Graph finished.")]}

    def fail_finish(*args, **kwargs):
        raise RuntimeError("simulated atomic finalization failure")

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: SuccessfulGraph())
    monkeypatch.setattr(agent_chat, "finish_conversation_execution_fence_in_transaction", fail_finish)
    key = str(uuid4())
    response = client.post(
        "/api/agent/chat",
        json={"message": "finish but do not save", "session_id": session_id},
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    assert response.status_code == 503
    with factory() as db:
        turn = db.scalar(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id,
            ConversationTurn.idempotency_key == key,
        ))
        session = load_conversation_session(
            db, session_id=UUID(session_id), user_id=user_id,
            supported_cities=SETTINGS.supported_cities,
        )
        claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
        fence = db.scalar(select(ConversationExecutionFence).where(
            ConversationExecutionFence.turn_id == turn.id
        ))
        assert turn.status == "UNCERTAIN"
        assert turn.completed_response is None
        assert session.version == version_before
        assert session.conversation_state == state_before
        assert claim is not None and claim.active_turn_id == turn.id
        assert fence is not None and fence.state == "REVOKED"


def test_simultaneous_different_keys_same_session_only_one_enters_graph(chat_context, monkeypatch):
    """SQLite requests use distinct Sessions; only the claim winner executes."""
    client, factory = chat_context
    user_id, _initial_token = _user(factory)

    def token_with_nonce(nonce: str) -> str:
        now = datetime.now(UTC)
        return jwt.encode({
            "sub": str(user_id),
            "iat": now,
            "exp": now + timedelta(minutes=15),
            "iss": SETTINGS.jwt_issuer,
            "aud": SETTINGS.jwt_audience,
            "nonce": nonce,
        }, SECRET, algorithm="HS256")

    token_a = token_with_nonce("claim-session-a")
    token_b = token_with_nonce("claim-session-b")
    session_id = _create_chat_with_history(client, token_a, monkeypatch)
    graph_started = Event()
    release_graph = Event()
    graph_calls: list[tuple[str, str]] = []

    class HeldGraph:
        async def ainvoke(self, state, config):
            message = next(item.content for item in reversed(state["messages"])
                           if getattr(item, "type", None) == "human")
            graph_calls.append((message, config["configurable"]["authorization"]))
            graph_started.set()
            assert await asyncio.to_thread(release_graph.wait, 10)
            return {**state, "messages": [
                *state["messages"], AIMessage(content=f"reply:{message}", id=f"reply-{message}")
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: HeldGraph())
    requests = [
        ("turn-alpha", token_a, str(uuid4())),
        ("turn-beta", token_b, str(uuid4())),
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(
                client.post,
                "/api/agent/chat",
                json={"message": message, "session_id": session_id},
                headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
            ): message
            for message, token, key in requests
        }
        assert graph_started.wait(timeout=5)
        # The graph winner is deliberately held. Thus the first completed HTTP
        # request must be the other turn's claim conflict, not a timed guess.
        loser_future = next(as_completed(futures, timeout=10))
        loser_response = loser_future.result()
        loser_message = futures[loser_future]
        assert loser_response.status_code == 409
        assert loser_message not in {message for message, _token in graph_calls}
        with factory() as db:
            claim = db.get(ConversationSessionTurnClaim, UUID(session_id))
            assert claim is not None
            winner_turn = db.get(ConversationTurn, claim.active_turn_id)
            assert winner_turn is not None and winner_turn.status == "IN_PROGRESS"
        release_graph.set()
        winner_response = next(future.result(timeout=15) for future in futures if future is not loser_future)

    assert winner_response.status_code == 200
    assert len(graph_calls) == 1
    winner_message, winner_bearer = graph_calls[0]
    expected_bearer = dict((message, f"Bearer {token}") for message, token, _key in requests)[winner_message]
    assert winner_bearer == expected_bearer
    assert winner_response.json()["assistant_message"] == f"reply:{winner_message}"
    with factory() as db:
        assert db.get(ConversationSessionTurnClaim, UUID(session_id)) is None
        assert db.get(ConversationTurn, winner_turn.id).status == "COMPLETED"
        turns_by_key = {
            key: db.scalar(select(ConversationTurn).where(ConversationTurn.idempotency_key == key))
            for _message, _token, key in requests
        }
        winner_key = next(key for message, _token, key in requests if message == winner_message)
        loser_key = next(key for message, _token, key in requests if message == loser_message)
        assert turns_by_key[winner_key] is not None
        assert turns_by_key[winner_key].id == winner_turn.id
        assert turns_by_key[winner_key].status == "COMPLETED"
        assert turns_by_key[loser_key] is None


def test_delayed_stale_session_snapshot_conflicts_before_graph_execution(chat_context, monkeypatch):
    """A delayed version-N load cannot claim after a winner commits version N+1."""
    client, factory = chat_context
    user_id, token = _user(factory)
    with factory.begin() as db:
        session = ConversationSession(
            user_id=user_id,
            conversation_state={"messages": []},
            version=1,
        )
        db.add(session)
        db.flush()
        session_id = session.id

    delayed_loaded = Event()
    continue_delayed = Event()
    call_lock = Lock()
    load_calls = 0
    real_load = agent_chat.load_conversation_session

    def load_with_delayed_snapshot(db, **kwargs):
        nonlocal load_calls
        row = real_load(db, **kwargs)
        with call_lock:
            load_calls += 1
            is_delayed_request = load_calls == 1
        if not is_delayed_request:
            return row
        snapshot = SimpleNamespace(
            id=row.id,
            version=row.version,
            conversation_state={"messages": list(row.conversation_state["messages"])},
            pending_order_confirmation_id=row.pending_order_confirmation_id,
            pending_order_high_value_ack=row.pending_order_high_value_ack,
        )
        # End the read transaction and return its connection before waiting,
        # keeping the concurrency test representative of the route's short DB
        # transaction boundary.
        db.close()
        delayed_loaded.set()
        assert continue_delayed.wait(timeout=30)
        return snapshot

    monkeypatch.setattr(agent_chat, "load_conversation_session", load_with_delayed_snapshot)
    graph_calls: list[str] = []

    class FakeGraph:
        async def ainvoke(self, state, config):
            message = next(
                item.content for item in reversed(state["messages"])
                if getattr(item, "type", None) == "human"
            )
            graph_calls.append(message)
            return {
                **state,
                "messages": [
                    *state["messages"],
                    AIMessage(content=f"reply:{message}", id=f"reply-{message}"),
                ],
            }

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    delayed_headers = {
        "Authorization": f"Bearer {token}",
        "Idempotency-Key": str(uuid4()),
    }
    winner_key = str(uuid4())
    with ThreadPoolExecutor(max_workers=2) as pool:
        delayed_future = pool.submit(
            client.post,
            "/api/agent/chat",
            json={"message": "delayed stale request", "session_id": str(session_id)},
            headers=delayed_headers,
        )
        assert delayed_loaded.wait(timeout=5)

        # Use an independent TestClient portal: the delayed request is blocked
        # synchronously in the mocked loader, so its own portal must not also
        # serve the winner while that event loop is blocked.
        with TestClient(app, raise_server_exceptions=False) as winner_client:
            winner = winner_client.post(
                "/api/agent/chat",
                json={"message": "winning request", "session_id": str(session_id)},
                headers={"Authorization": f"Bearer {token}", "Idempotency-Key": winner_key},
            )
        assert winner.status_code == 200
        assert graph_calls == ["winning request"]
        with factory() as db:
            after_winner = db.get(ConversationSession, session_id)
            assert after_winner.version == 2
            winning_turn = db.scalar(select(ConversationTurn).where(
                ConversationTurn.idempotency_key == winner_key
            ))
            assert winning_turn is not None and winning_turn.status == "COMPLETED"
            assert db.get(ConversationSessionTurnClaim, session_id) is None

        continue_delayed.set()
        delayed = delayed_future.result(timeout=30)

    assert delayed.status_code == 409, delayed.json()
    assert delayed.json() == {"detail": "Conversation session already has an active turn"}
    assert graph_calls == ["winning request"]
    with factory() as db:
        persisted = db.get(ConversationSession, session_id)
        assert persisted.version == 2
        history = deserialize_conversation_state(
            persisted.conversation_state, supported_cities=SETTINGS.supported_cities
        )["messages"]
        assert [message.content for message in history if getattr(message, "type", None) == "human"] == [
            "winning request"
        ]
        turns = db.scalars(select(ConversationTurn).where(
            ConversationTurn.user_id == user_id
        )).all()
        assert len(turns) == 1
        assert turns[0].id == winning_turn.id
        assert turns[0].status == "COMPLETED"
        assert db.get(ConversationSessionTurnClaim, session_id) is None


def test_invalid_jwt_never_loads_session(chat_context, monkeypatch):
    client, _factory = chat_context
    loads = []
    monkeypatch.setattr(agent_chat, "load_conversation_session", lambda *a, **k: loads.append(True))
    response = client.post("/api/agent/chat", json={"message": "hello", "session_id": str(uuid4())},
                           headers={"Authorization": "Bearer invalid"})
    assert response.status_code == 401
    assert loads == []


@pytest.mark.parametrize("failure", ["graph", "serialization"])
def test_failed_first_turn_rolls_back_new_session(chat_context, monkeypatch, failure):
    from langchain_core.messages import AIMessage

    client, factory = chat_context
    _user_id, token = _user(factory)

    class FakeGraph:
        async def ainvoke(self, state, config):
            if failure == "graph":
                raise RuntimeError("private graph failure")
            call = AIMessage(content="", tool_calls=[{
                "type": "tool_call", "id": "preview-001", "name": "preview_order",
                "args": {"delivery_latitude": 18.5, "delivery_longitude": 73.8},
            }])
            return {**state, "messages": [*state["messages"], call],
                    "conversation_stage": "tool_use"}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: FakeGraph())
    response = client.post("/api/agent/chat", json={"message": "test"},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(ConversationSession)) == 0
        turns = db.scalars(select(ConversationTurn)).all()
        assert len(turns) == 1
        assert turns[0].status == "UNCERTAIN"


def _create_chat_with_history(client, token, monkeypatch, *, tool_history=False):
    """Create a persisted conversation whose LangChain message IDs survive reload."""
    if tool_history:
        class InitialGraph:
            async def ainvoke(self, state, config):
                call = AIMessage(content="", tool_calls=[
                    {"type": "tool_call", "id": "restaurant-search-a", "name": "search_restaurants", "args": {}},
                    {"type": "tool_call", "id": "restaurant-search-b", "name": "search_restaurants", "args": {}},
                ])
                return {**state, "messages": [
                    *state["messages"], call,
                    ToolMessage(content="[]", tool_call_id="restaurant-search-a", name="search_restaurants"),
                    ToolMessage(content="[]", tool_call_id="restaurant-search-b", name="search_restaurants"),
                    AIMessage(content="Earlier results."),
                ]}
    else:
        class InitialGraph:
            async def ainvoke(self, state, config):
                return {**state, "messages": [*state["messages"], AIMessage(content="Earlier results.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: InitialGraph())
    response = client.post("/api/agent/chat", json={"message": "Find restaurants"},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    return response.json()["session_id"]


@pytest.mark.parametrize("replayed_kind", ["ai", "tool"])
def test_chat_rejects_replayed_prior_message_identity_without_saving(chat_context, monkeypatch, replayed_kind):
    client, factory = chat_context
    user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch, tool_history=replayed_kind == "tool")
    with factory() as db:
        before = load_conversation_session(db, session_id=UUID(session_id), user_id=user_id,
                                           supported_cities=SETTINGS.supported_cities)
        before_version = before.version
        before_state = before.conversation_state

    class ReplayingGraph:
        async def ainvoke(self, state, config):
            prior = next(message for message in state["messages"]
                         if getattr(message, "type", None) == replayed_kind)
            return {**state, "messages": [
                *state["messages"], prior, AIMessage(content="A new response.")
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: ReplayingGraph())
    response = client.post("/api/agent/chat", json={"message": "follow up", "session_id": session_id},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Agent service is temporarily unavailable"}
    with factory() as db:
        after = load_conversation_session(db, session_id=UUID(session_id), user_id=user_id,
                                          supported_cities=SETTINGS.supported_cities)
        assert after.version == before_version
        assert after.conversation_state == before_state


@pytest.mark.parametrize("mutation", ["modified", "reordered"])
def test_chat_rejects_modified_or_reordered_input_prefix(chat_context, monkeypatch, mutation):
    client, factory = chat_context
    _user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)

    class BadPrefixGraph:
        async def ainvoke(self, state, config):
            prefix = list(state["messages"])
            if mutation == "modified":
                prefix[0] = HumanMessage(content="changed original", id=prefix[0].id)
            else:
                prefix[0], prefix[1] = prefix[1], prefix[0]
            return {**state, "messages": [*prefix, AIMessage(content="This must not save.")]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: BadPrefixGraph())
    response = client.post("/api/agent/chat", json={"message": "follow up", "session_id": session_id},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 503


def test_chat_allows_identical_text_with_distinct_message_identity(chat_context, monkeypatch):
    client, factory = chat_context
    _user_id, token = _user(factory)
    session_id = _create_chat_with_history(client, token, monkeypatch)

    class RepeatedPhraseGraph:
        async def ainvoke(self, state, config):
            previous = next(message for message in state["messages"]
                            if getattr(message, "type", None) == "ai")
            assert previous.content == "Earlier results."
            return {**state, "messages": [
                *state["messages"], AIMessage(content=previous.content, id="new-distinct-ai-message")
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: RepeatedPhraseGraph())
    response = client.post("/api/agent/chat", json={"message": "say it again", "session_id": session_id},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["assistant_message"] == "Earlier results."


def test_chat_accepts_valid_multi_tool_message_sequence(chat_context, monkeypatch):
    client, factory = chat_context
    _user_id, token = _user(factory)

    class MultiToolGraph:
        async def ainvoke(self, state, config):
            call = AIMessage(content="", tool_calls=[
                {"type": "tool_call", "id": "multi-a", "name": "search_restaurants", "args": {}},
                {"type": "tool_call", "id": "multi-b", "name": "search_restaurants", "args": {}},
            ])
            return {**state, "messages": [
                *state["messages"], call,
                ToolMessage(content="[]", tool_call_id="multi-a", name="search_restaurants"),
                ToolMessage(content="[]", tool_call_id="multi-b", name="search_restaurants"),
                AIMessage(content="Both searches completed."),
            ]}

    monkeypatch.setattr(agent_chat, "create_agent_graph", lambda: MultiToolGraph())
    response = client.post("/api/agent/chat", json={"message": "Search twice"},
                           headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["assistant_message"] == "Both searches completed."
