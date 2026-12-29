"""Authenticated, single-turn conversational agent endpoint."""

from __future__ import annotations

from typing import Any
from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.auth import get_auth_settings, get_current_user
from backend.app.config import Settings
from backend.app.database import get_db
from backend.app.models import ConversationTurn, Order, OrderConfirmation, ToolActivitySnapshot, User
from backend.app.services.conversation_sessions import (
    ConversationSessionNotFound,
    ConversationSessionVersionConflict,
    create_conversation_session,
    deserialize_conversation_state,
    load_conversation_session,
    save_conversation_state,
    sanitize_conversation_message,
    serialize_conversation_state,
)
from backend.app.services.conversation_turns import (
    ConversationExecutionFenceConflict,
    ConversationExecutionIdentity,
    ConversationSessionTurnClaimConflict,
    ConversationTurnAlreadyExists,
    ConversationTurnFingerprintConflict,
    ConversationTurnReconciliationConflict,
    ConversationTurnNotFound,
    InvalidConversationTurn,
    canonicalize_idempotency_key,
    claim_conversation_session_turn,
    activate_conversation_execution_fence,
    fingerprint_chat_request,
    load_conversation_turn_for_request,
    mark_conversation_turn_uncertain_and_revoke_fence,
    finish_conversation_execution_fence_in_transaction,
    release_conversation_session_turn_claim_in_transaction,
    release_unstarted_conversation_turn,
    reserve_conversation_turn,
    validate_completed_response,
)
from backend.app.services.execution_grants import issue_execution_grant
from agent.order_action_policy import (
    HIGH_VALUE_ACK_PHRASE,
    explicitly_acknowledges_high_value,
    explicitly_approves_order,
    explicit_order_action,
)

class SanitizedChatRoute(APIRoute):
    """Hide rejected input values for requests handled by the chat router only."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def sanitized_handler(request: Request) -> Response:
            try:
                return await original_handler(request)
            except RequestValidationError:
                # Do not inspect or serialize the exception: it can contain raw
                # body/header values such as credentials or trusted config.
                return JSONResponse(status_code=422, content={"detail": "Invalid chat request"})

        return sanitized_handler


router = APIRouter(prefix="/api/agent", tags=["agent"], route_class=SanitizedChatRoute)


def create_agent_graph() -> Any:
    """Load the optional agent runtime only when the chat endpoint is used."""
    from agent.graph import create_agent_graph as build_graph

    return build_graph()


def _same_history_message(actual: Any, expected: Any) -> bool:
    """Compare persisted message identity and semantics across graph execution."""
    return all(
        getattr(actual, field, None) == getattr(expected, field, None)
        for field in ("type", "id", "content", "tool_calls", "tool_call_id", "name")
    )


def _validate_graph_response_history(messages: Any, input_messages: list[Any]) -> None:
    """Require LangGraph to preserve its input prefix without adding human turns."""
    if (
        not isinstance(messages, (list, tuple))
        or len(messages) < len(input_messages)
        or any(not _same_history_message(actual, expected)
               for actual, expected in zip(messages[:len(input_messages)], input_messages))
        or any(getattr(message, "type", None) == "human" for message in messages[len(input_messages):])
        or _has_replayed_message_identity(messages, len(input_messages))
    ):
        raise ValueError("agent returned an invalid conversation history")


def _has_replayed_message_identity(messages: list[Any] | tuple[Any, ...], prefix_length: int) -> bool:
    """Reject repeated message IDs without treating repeated text as a replay."""
    prefix_ids = [getattr(message, "id", None) for message in messages[:prefix_length]]
    if any(not isinstance(message_id, str) or not message_id for message_id in prefix_ids):
        return True
    seen = set(prefix_ids)
    for message in messages[prefix_length:]:
        message_id = getattr(message, "id", None)
        # LangGraph's messages reducer normally assigns IDs. Assign one here for
        # otherwise valid newly generated messages so later persisted turns have a
        # durable identity. Existing IDs are never rewritten.
        if message_id is None:
            message_id = str(uuid4())
            message.id = message_id
        if not isinstance(message_id, str) or not message_id or message_id in seen:
            return True
        seen.add(message_id)
    return False


def _last_assistant_prompt_matches(state: dict[str, Any], phrase: str) -> bool:
    """Approval is valid only after this session displayed the matching prompt."""
    messages = state.get("messages")
    if not isinstance(messages, (list, tuple)):
        return False
    latest_assistant = next(
        (message for message in reversed(messages)
         if getattr(message, "type", None) == "ai"),
        None,
    )
    content = getattr(latest_assistant, "content", None)
    return isinstance(content, str) and phrase in content


def _session_confirmation_state(
    db: Session, *, session_id: UUID | None, user_id: UUID
) -> tuple[UUID | None, str]:
    """Return the private current preview and a content-free state reason."""
    from backend.app.models import ConversationSession

    if session_id is None:
        return None, "no_pending_confirmation"
    session = db.scalar(
        select(ConversationSession).where(
            ConversationSession.id == session_id,
            ConversationSession.user_id == user_id,
        )
    )
    confirmation_id = session.pending_order_confirmation_id if session is not None else None
    if confirmation_id is None:
        return None, "no_pending_confirmation"
    confirmation = db.scalar(
        select(OrderConfirmation).where(
            OrderConfirmation.id == confirmation_id,
        )
    )
    if confirmation is None:
        return None, "confirmation_missing"
    if confirmation.user_id != user_id:
        return None, "confirmation_owner_mismatch"
    placed = db.scalar(
        select(Order.id).where(Order.confirmation_id == confirmation_id, Order.user_id == user_id)
    )
    if placed is not None:
        return confirmation_id, "already_placed"
    if confirmation.consumed_at is not None:
        return None, "confirmation_consumed"
    expiry = confirmation.expires_at
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=UTC)
    if expiry <= datetime.now(UTC):
        return None, "confirmation_expired"
    return confirmation_id, "confirmation_available"


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=20_000)
    session_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be empty")
        return value


class AgentChatResponse(BaseModel):
    session_id: UUID
    assistant_message: str
    conversation_stage: str | None = None
    pending_clarification_question: str | None = None
    missing_required_information: list[str] = Field(default_factory=list)
    tool_events: list[ToolActivitySnapshot] = Field(default_factory=list, max_length=12)


_ACTIVITY_TOOL_NAMES = frozenset({
    "search_restaurants", "get_menu", "add_to_cart", "view_cart", "preview_order",
    "place_order", "track_order", "cancel_order",
})
_POTENTIALLY_UNCERTAIN_TOOLS = frozenset({"add_to_cart", "place_order", "cancel_order"})


def _verified_tool_events(messages: Any, *, start_index: int) -> list[ToolActivitySnapshot]:
    """Project only completed tool-call/result pairs into safe UI activity."""
    if not isinstance(messages, (list, tuple)):
        return []
    names_by_call_id: dict[str, str] = {}
    for message in messages[start_index:]:
        if getattr(message, "type", None) != "ai":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if (isinstance(call, dict) and isinstance(call.get("id"), str)
                    and isinstance(call.get("name"), str)
                    and call["name"] in _ACTIVITY_TOOL_NAMES):
                names_by_call_id[call["id"]] = call["name"]
    events: list[ToolActivitySnapshot] = []
    for message in messages[start_index:]:
        if getattr(message, "type", None) != "tool":
            continue
        tool_name = names_by_call_id.get(getattr(message, "tool_call_id", None))
        if tool_name is None or getattr(message, "name", None) not in (None, tool_name):
            continue
        if getattr(message, "status", None) == "error":
            event_state = "uncertain" if tool_name in _POTENTIALLY_UNCERTAIN_TOOLS else "failed"
        else:
            event_state = "succeeded"
        events.append(ToolActivitySnapshot(tool_name=tool_name, state=event_state))
    return events[:12]


@router.post("/chat", response_model=AgentChatResponse)
async def chat(
    body: AgentChatRequest,
    request: Request,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_auth_settings),
    db: Session = Depends(get_db),
) -> AgentChatResponse:
    """Run one authenticated turn in an owner-scoped persisted conversation."""
    try:
        if idempotency_key_header is None:
            raise InvalidConversationTurn("A valid Idempotency-Key header is required.")
        idempotency_key = canonicalize_idempotency_key(idempotency_key_header)
    except InvalidConversationTurn:
        raise HTTPException(
            status_code=422,
            detail="Idempotency-Key must be a valid UUID",
        ) from None
    turn = None
    graph_started = False
    fence_activation_attempted = False
    order_approval_attempted = False
    execution_identity: ConversationExecutionIdentity | None = None
    claim_acquired = False
    reserved_turn_id: UUID | None = None
    turn_owner_id: UUID | None = None
    from agent.chat_diagnostics import (
        ChatDiagnosticContext,
        bind_chat_diagnostics,
        emit_chat_stage,
        log_approval_gate,
        log_chat_failure,
        mark_finalization_committed,
        reset_chat_diagnostics,
    )
    from agent.order_action_context import (
        OrderActionContext,
        bind_order_action_context,
        reset_order_action_context,
    )
    diagnostic_token = bind_chat_diagnostics(ChatDiagnosticContext())
    order_action_context = OrderActionContext()
    order_action_token = bind_order_action_context(order_action_context)
    try:
        try:
            request_fingerprint = fingerprint_chat_request(body.message, body.session_id)
        except InvalidConversationTurn:
            raise HTTPException(status_code=422, detail="Chat request is invalid") from None

        # Completed requests replay their validated response before touching the
        # session, claims, graph, MCP URL, or Commerce. In-progress and uncertain
        # turns remain conflicts; an absent owner-scoped key proceeds to a fresh
        # reservation, whose uniqueness check closes concurrent insert races.
        try:
            existing_turn = load_conversation_turn_for_request(
                db,
                user_id=current_user.id,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
            )
        except ConversationTurnNotFound:
            existing_turn = None
        if existing_turn is not None:
            if existing_turn.status == "COMPLETED":
                # load_conversation_turn_for_request already validates the full
                # strict snapshot and checks that its session matches the ledger.
                saved_response = validate_completed_response(existing_turn.completed_response)
                return AgentChatResponse.model_validate(saved_response)
            raise ConversationTurnAlreadyExists(
                "This request is already in progress or has completed."
            )

        if not settings.mcp_server_url:
            raise HTTPException(status_code=503, detail="Agent service is not configured")
        authorization = request.headers.get("authorization")
        if not authorization:
            # get_current_user normally rejects this first; retain a fail-closed check.
            raise HTTPException(status_code=401, detail="Invalid or expired bearer token", headers={"WWW-Authenticate": "Bearer"})
        from langchain_core.messages import HumanMessage
        from agent.mcp_client import validate_mcp_url

        validate_mcp_url(settings.mcp_server_url)
        profile = current_user.dietary_profile
        profile_city = profile.city if profile is not None else None
        supported = {city.casefold(): city for city in settings.supported_cities}
        validated_city = supported.get(profile_city.strip().casefold()) if isinstance(profile_city, str) else None
        saved_delivery_location_available = bool(
            profile is not None
            and profile.delivery_latitude is not None
            and profile.delivery_longitude is not None
        )
        invocation_config: dict[str, Any] = {"configurable": {
            "mcp_url": settings.mcp_server_url,
            "authorization": authorization,
            "supported_cities": settings.supported_cities,
            # These authenticated profile signals are consumed only by the
            # deterministic fallback parser. The model receives messages only.
            "trusted_profile_diet": profile.diet if profile is not None else None,
            "trusted_profile_allergens": tuple(profile.allergens or ()) if profile is not None else (),
            "trusted_profile_budget": profile.budget if profile is not None else None,
            # Non-sensitive availability signal for model guidance. Coordinates
            # stay in this server-owned config and are consumed only by the guard.
            "saved_delivery_location_available": saved_delivery_location_available,
            "trusted_order_confirmation_available": False,
            "trusted_order_placement_approved": False,
            "trusted_high_value_preview_acknowledged": False,
            "high_value_acknowledged": False,
        }}
        parsed_order_action = explicit_order_action(body.message)
        if parsed_order_action is not None:
            action, requested_order_id = parsed_order_action
            invocation_config["configurable"]["trusted_order_action_kind"] = (
                "track_order" if action == "track" else "cancel_order"
            )
            if requested_order_id is not None:
                invocation_config["configurable"]["trusted_order_action_id"] = requested_order_id
        if validated_city:
            invocation_config["configurable"]["trusted_profile_city"] = validated_city
        # Coordinates are read only from the authenticated, validated profile.
        # The graph passes them to the preview tool after its guard and removes
        # them from persisted/assistant-visible tool summaries.
        if (profile is not None and profile.delivery_latitude is not None
                and profile.delivery_longitude is not None):
            invocation_config["configurable"]["trusted_delivery_location"] = {
                "latitude": str(profile.delivery_latitude),
                "longitude": str(profile.delivery_longitude),
            }

        if body.session_id is None:
            state: dict[str, Any] = {"messages": []}
            session_id = None
            expected_version = None
            pending_high_value_ack = False
        else:
            session = load_conversation_session(
                db,
                session_id=body.session_id,
                user_id=current_user.id,
                supported_cities=settings.supported_cities,
            )
            state = deserialize_conversation_state(
                session.conversation_state,
                supported_cities=settings.supported_cities,
            )
            session_id = session.id
            expected_version = session.version
            pending_high_value_ack = session.pending_order_high_value_ack is True

        pending_confirmation_id, confirmation_state = _session_confirmation_state(
            db, session_id=session_id, user_id=current_user.id
        )
        approval_phrase_matched = explicitly_approves_order(body.message)
        order_approval = (
            pending_confirmation_id is not None
            and approval_phrase_matched
        )
        order_approval_attempted = approval_phrase_matched
        if approval_phrase_matched:
            log_approval_gate("approved" if order_approval else confirmation_state)
        elif confirmation_state in {"confirmation_available", "already_placed"}:
            log_approval_gate("approval_phrase_not_matched")

        if approval_phrase_matched and not order_approval:
            invocation_config["configurable"]["trusted_order_approval_rejection_reason"] = confirmation_state

        high_value_ack = (
            pending_high_value_ack
            and _last_assistant_prompt_matches(state, HIGH_VALUE_ACK_PHRASE)
            and explicitly_acknowledges_high_value(body.message)
        )
        invocation_config["configurable"].update({
            "trusted_order_confirmation_available": pending_confirmation_id is not None,
            "trusted_order_placement_approved": order_approval,
            "trusted_high_value_preview_acknowledged": high_value_ack,
            "high_value_acknowledged": high_value_ack,
        })
        if pending_confirmation_id is not None:
            invocation_config["configurable"]["trusted_order_confirmation_id"] = str(pending_confirmation_id)

        turn = reserve_conversation_turn(
            db,
            user_id=current_user.id,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            session_id=session_id,
        )
        # Preserve scalar IDs for exception handling: rollback expires ORM rows,
        # and reading their attributes afterward can autobegin a transaction
        # before a clean-session lifecycle helper is called.
        reserved_turn_id = turn.id
        turn_owner_id = current_user.id
        # reserve_conversation_turn commits the unique IN_PROGRESS row before any
        # model or MCP execution. New-session requests keep null in the fingerprint.
        if session_id is not None:
            # Claim helper requires a clean Session; reservation committed above.
            claim_conversation_session_turn(
                db,
                user_id=current_user.id,
                session_id=session_id,
                turn_id=turn.id,
                expected_session_version=expected_version,
            )
            claim_acquired = True
        state["messages"] = [
            *state.get("messages", []),
            HumanMessage(content=sanitize_conversation_message(body.message), id=str(uuid4())),
        ]

        # Build the graph before committing the execution boundary. If runtime
        # construction fails, no model or MCP execution was authorized and the
        # unstarted reservation can be cleaned up safely.
        emit_chat_stage("before_graph")
        graph = create_agent_graph()
        # This commits the execution-start marker and server-owned fence in one
        # short transaction. Existing-session activation is bound to the exact
        # claim; new-session activation is turn-scoped. A graph is never invoked
        # if activation fails or its commit acknowledgement is ambiguous.
        fence_activation_attempted = True
        execution_identity = activate_conversation_execution_fence(
            db,
            turn_id=turn.id,
            user_id=current_user.id,
            expected_session_version=expected_version,
        )
        # Activation has committed. Grant issuance independently checks the
        # exact ACTIVE fence and closes its short read transaction before the
        # token is bound to the request-local MCP transport context.
        execution_grant = issue_execution_grant(
            db,
            identity=execution_identity,
            settings=settings,
        )
        from agent.execution_grant_context import bind_execution_grant

        # The grant is deliberately absent from LangGraph config and state. The
        # ContextVar is scoped to this exact first-party MCP URL and reset even
        # when graph execution raises or is cancelled.
        with bind_execution_grant(settings.mcp_server_url, execution_grant):
            graph_started = True
            emit_chat_stage("graph_invocation")
            result = await graph.ainvoke(state, config=invocation_config)
        emit_chat_stage("response_validation")
        messages = result.get("messages", [])
        input_messages = state["messages"]
        _validate_graph_response_history(messages, input_messages)
        assistant = next((message.content for message in reversed(messages)
                          if getattr(message, "type", None) == "ai" and isinstance(message.content, str)), None)
        if assistant is None:
            raise ValueError("assistant response missing")
        if order_action_context.placement_order_id is not None:
            if order_action_context.placement_status is None or order_action_context.placement_total is None:
                raise ConversationTurnReconciliationConflict("Commerce placement response is incomplete.")
            from decimal import Decimal, InvalidOperation

            try:
                placed_total = Decimal(order_action_context.placement_total)
                if not placed_total.is_finite() or placed_total < 0:
                    raise ValueError("invalid order total")
            except (InvalidOperation, ValueError):
                raise ConversationTurnReconciliationConflict("Commerce placement response is incomplete.") from None
            assistant = (
                f"Order placed successfully. Order ID: {order_action_context.placement_order_id}. "
                f"Status: {order_action_context.placement_status}. Total: {chr(0x20b9)}{placed_total:.2f} INR."
            )
        # Validate before any save. In particular, preview calls containing delivery
        # coordinates remain unpersistable, and a failed first turn creates no row.
        serialize_conversation_state(result, supported_cities=settings.supported_cities)
        emit_chat_stage("persistence")
        if session_id is None:
            session = create_conversation_session(
                db,
                user_id=current_user.id,
                state=result,
                supported_cities=settings.supported_cities,
            )
            session_id = session.id
        else:
            session = save_conversation_state(
                db,
                session_id=session_id,
                user_id=current_user.id,
                expected_version=expected_version,
                state=result,
                supported_cities=settings.supported_cities,
            )
        response = AgentChatResponse(
            session_id=session_id,
            assistant_message=assistant,
            conversation_stage=result.get("conversation_stage"),
            pending_clarification_question=result.get("pending_clarification_question"),
            missing_required_information=result.get("missing_required_information", []),
            tool_events=_verified_tool_events(messages, start_index=len(input_messages)),
        )
        if order_action_context.preview_confirmation_id is not None:
            confirmation = db.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.id == order_action_context.preview_confirmation_id,
                    OrderConfirmation.user_id == current_user.id,
                )
            )
            if confirmation is None or confirmation.consumed_at is not None:
                raise ConversationTurnReconciliationConflict(
                    "The preview confirmation is no longer available."
                )
            session.pending_order_confirmation_id = confirmation.id
            session.pending_order_high_value_ack = False
        elif order_action_context.preview_requires_high_value_ack:
            session.pending_order_confirmation_id = None
            session.pending_order_high_value_ack = True
        elif order_action_context.placement_order_id is not None:
            # Keep the consumed confirmation as this session's authenticated
            # placement-status recovery link. Commerce returns the existing
            # order for this confirmation and never creates a second order.
            session.pending_order_high_value_ack = False
        elif order_action_context.cart_mutation_confirmed:
            session.pending_order_confirmation_id = None
            session.pending_order_high_value_ack = False
        # Session state and the completed response become durable in one commit.
        # A success is returned only after both have been committed.
        completed_snapshot = validate_completed_response(response.model_dump(mode="json"))
        emit_chat_stage("finalization")
        completed = db.execute(
            update(ConversationTurn)
            .where(
                ConversationTurn.id == turn.id,
                ConversationTurn.user_id == current_user.id,
                ConversationTurn.status == "IN_PROGRESS",
                ConversationTurn.execution_started_at.is_not(None),
                ConversationTurn.completed_response.is_(None),
            )
            .values(
                session_id=session_id,
                completed_response=completed_snapshot,
                status="COMPLETED",
            )
        )
        if completed.rowcount != 1:
            raise ConversationTurnReconciliationConflict(
                "The conversation turn is no longer eligible for completion."
            )
        # Fence finish, response/session persistence, completed status, and claim
        # release are committed together below. A rollback leaves the active
        # fence and claim for conservative UNCERTAIN handling.
        finish_conversation_execution_fence_in_transaction(
            db,
            user_id=current_user.id,
            turn_id=turn.id,
            execution_id=execution_identity.execution_id,
            generation=execution_identity.generation,
            session_id=execution_identity.session_id,
        )
        if claim_acquired and session_id is not None:
            release_conversation_session_turn_claim_in_transaction(
                db,
                user_id=current_user.id,
                session_id=session_id,
                turn_id=turn.id,
            )
        db.commit()
        mark_finalization_committed()
        return response
    except (ConversationTurnAlreadyExists, ConversationTurnFingerprintConflict):
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This Idempotency-Key has already been used for a chat turn",
        ) from None
    except (ConversationTurnReconciliationConflict, ConversationExecutionFenceConflict):
        db.rollback()
        # Reconciliation is terminal. The IN_PROGRESS-only uncertainty update
        # cannot overwrite it, and the finalization rollback preserves whichever
        # status and claim/audit transaction won.
        if turn is not None and graph_started:
            try:
                mark_conversation_turn_uncertain_and_revoke_fence(
                    db,
                    turn_id=reserved_turn_id,
                    user_id=turn_owner_id,
                    execution_identity=execution_identity,
                )
            except Exception:
                db.rollback()
        elif turn is not None and fence_activation_attempted and execution_identity is None:
            # The activation service's typed conflict is a definite, rolled-back
            # precondition/uniqueness failure. Remove only this still-unstarted
            # owner-scoped reservation; ambiguous database errors take the generic
            # path below and deliberately retain the idempotency record.
            try:
                release_unstarted_conversation_turn(
                    db, turn_id=reserved_turn_id, user_id=turn_owner_id
                )
            except Exception:
                db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Conversation turn is no longer available",
        ) from None
    except ConversationSessionTurnClaimConflict:
        if order_approval_attempted:
            log_approval_gate("session_claim_conflict")
        # A competing turn owns this session. The failed claim helper rolled back
        # its transaction; remove only this request's unstarted reservation. The
        # FK cascade can remove only a claim referencing this exact turn, never the
        # other request's winning claim.
        db.rollback()
        if turn is not None and not graph_started:
            try:
                release_unstarted_conversation_turn(
                    db, turn_id=reserved_turn_id, user_id=turn_owner_id
                )
            except Exception:
                db.rollback()
        elif turn is not None:
            try:
                mark_conversation_turn_uncertain_and_revoke_fence(
                    db,
                    turn_id=reserved_turn_id,
                    user_id=turn_owner_id,
                    execution_identity=execution_identity,
                )
            except Exception:
                db.rollback()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent service is temporarily unavailable",
            ) from None
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Conversation session already has an active turn",
        ) from None
    except ConversationSessionNotFound:
        db.rollback()
        if turn is not None:
            try:
                if graph_started or fence_activation_attempted:
                    mark_conversation_turn_uncertain_and_revoke_fence(
                        db,
                        turn_id=reserved_turn_id,
                        user_id=turn_owner_id,
                        execution_identity=execution_identity,
                    )
                else:
                    release_unstarted_conversation_turn(db, turn_id=reserved_turn_id, user_id=turn_owner_id)
            except Exception:
                db.rollback()
            if graph_started or fence_activation_attempted:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Agent service is temporarily unavailable",
                ) from None
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Conversation session was not found") from None
    except ConversationSessionVersionConflict:
        if order_approval_attempted:
            log_approval_gate(
                "session_version_conflict" if graph_started else "session_claim_conflict"
            )
        db.rollback()
        if turn is not None and (graph_started or fence_activation_attempted):
            try:
                mark_conversation_turn_uncertain_and_revoke_fence(
                    db,
                    turn_id=reserved_turn_id,
                    user_id=turn_owner_id,
                    execution_identity=execution_identity,
                )
            except Exception:
                db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail="Conversation session was updated; submit the turn again") from None
    except Exception as exc:
        log_chat_failure(exc)
        db.rollback()
        if turn is not None:
            try:
                if graph_started or fence_activation_attempted:
                    mark_conversation_turn_uncertain_and_revoke_fence(
                        db,
                        turn_id=reserved_turn_id,
                        user_id=turn_owner_id,
                        execution_identity=execution_identity,
                    )
                else:
                    release_unstarted_conversation_turn(db, turn_id=reserved_turn_id, user_id=turn_owner_id)
            except Exception:
                # Keeping IN_PROGRESS is fail-closed: a duplicate remains blocked.
                db.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Agent service is temporarily unavailable") from None
    finally:
        reset_order_action_context(order_action_token)
        reset_chat_diagnostics(diagnostic_token)
